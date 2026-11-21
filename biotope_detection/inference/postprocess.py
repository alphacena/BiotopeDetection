"""Cleans up predicted label maps; used by the viewer.

Steps, each switchable: (1) Gaussian smoothing of the class probabilities
before the most likely label is chosen, (2) merging patches below a minimum
size per label into the most likely neighbouring label, (3) simplifying the
outlines of chosen labels (shared edges stay shared).
"""

import numpy as np
import torch
from scipy import ndimage

from biotope_detection import annotations
from biotope_detection.training import dataset

PIXEL_M = 0.4
# labels kept per pixel after smoothing (for the merge decisions of step 2)
TOP = 3
MIN_M2 = {
    1: 40,
    2: 20,
    3: 500,
    4: 500,
    5: 50,
    6: 100,
    7: 200,
    8: 20,
    9: 10,
    10: 40,
    11: 40,
    12: 40,
    13: 50,
    14: 25,
    15: 40,
    16: 20,
    17: 15,
    18: 200,
    19: 500,
    20: 80,
    21: 10,
}
SIMPLIFY = [21]  # Siedlung und Verkehr
TOLERANCE_M = 1.0
SMOOTH_M = 0.8
BIO = torch.tensor(annotations.BIOTOPE_LABELS)


def defaults():
    """Returns the default settings shown in the viewer."""
    return {
        "smooth_m": SMOOTH_M,
        "min_m2": {str(k): v for k, v in MIN_M2.items()},
        "simplify": SIMPLIFY,
        "tolerance_m": TOLERANCE_M,
    }


def _gauss(sigma_px, device):
    """Builds a normalised 1-D Gaussian kernel.

    Args:
        sigma_px: Standard deviation in px.
        device: Torch device.

    Returns:
        Tuple (kernel, radius).
    """
    r = max(1, int(np.ceil(3 * sigma_px)))
    k = torch.exp(
        -0.5
        * (
            torch.arange(-r, r + 1, dtype=torch.float32, device=device)
            / sigma_px
        )
        ** 2
    )
    return k / k.sum(), r


@torch.no_grad()
def top_labels(res, bias, smooth_m=0.0, device="cpu", band=512):
    """Computes the TOP most likely labels per pixel after smoothing.

    Args:
        res: Summarised prediction (viewer.summarise).
        bias: Biotope bias (biotope probabilities x e^bias).
        smooth_m: Gaussian standard deviation in m; 0 = no smoothing.
        device: Torch device.
        band: Rows processed at once.

    Returns:
        Tuple (labels (TOP, H, W) uint8, scores (TOP, H, W) float16).
    """
    _, h, w = res["lu_lab"].shape
    sigma = smooth_m / PIXEL_M
    k, r = _gauss(sigma, device) if sigma > 0 else (None, 0)
    labs = np.zeros((TOP, h, w), np.uint8)
    scores = np.zeros((TOP, h, w), np.float16)
    factor = torch.ones(dataset.NUM_CLASSES, 1, 1, device=device)
    factor[BIO] = float(np.exp(bias))
    for y0 in range(0, h, band):
        y1 = min(h, y0 + band)
        a, b = max(0, y0 - r), min(h, y1 + r)
        dense = torch.zeros(dataset.NUM_CLASSES, b - a, w, device=device)
        for lab, lp in (("lu_lab", "lu_lp"), ("bio_lab", "bio_lp")):
            idx = (
                torch.from_numpy(np.ascontiguousarray(res[lab][:, a:b]))
                .to(device)
                .long()
            )
            val = (
                torch.from_numpy(np.ascontiguousarray(res[lp][:, a:b]))
                .to(device)
                .float()
                .exp()
            )
            dense.scatter_(0, idx, val)
        # Separable Gaussian; beyond the area edge the edge pixels repeat.
        if k is not None:
            pad = (
                r,
                r,
                r - (y0 - a),
                r - (b - y1),
            )  # rows: only what the neighbouring rows do not give
            d = torch.nn.functional.pad(dense[None], pad, mode="replicate")
            d = torch.nn.functional.conv2d(
                d,
                k.view(1, 1, 1, -1).expand(dataset.NUM_CLASSES, 1, 1, -1),
                groups=dataset.NUM_CLASSES,
            )
            dense = torch.nn.functional.conv2d(
                d,
                k.view(1, 1, -1, 1).expand(dataset.NUM_CLASSES, 1, -1, 1),
                groups=dataset.NUM_CLASSES,
            )[0]  # (NUM_CLASSES, y1 - y0, w)
        else:
            dense = dense[:, y0 - a : y1 - a]
        dense = dense * factor
        v, i = dense.topk(TOP, dim=0)
        labs[:, y0:y1] = i.to(torch.uint8).cpu().numpy()
        scores[:, y0:y1] = v.half().cpu().numpy()
    return labs, scores


def remove_small(lab, top_lab, top_score, min_px, passes=3):
    """Merges patches below their minimum size into neighbouring labels.

    Args:
        lab: Label map.
        top_lab: Top labels per pixel (top_labels).
        top_score: Their scores.
        min_px: Minimum size in px per label (0 = none).
        passes: Repetitions for patches surrounded by other small ones.

    Returns:
        Cleaned label map.
    """
    from skimage.measure import label as cc_label

    lab = lab.copy()
    for _ in range(passes):
        comp = cc_label(
            lab, background=-1, connectivity=2
        )  # every pixel belongs to a patch
        sizes = np.bincount(comp.ravel())
        cls = np.zeros(len(sizes), np.int64)
        cls[comp.ravel()] = lab.ravel()
        small = sizes < min_px[cls]
        small[
            np.unique(
                np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]])
            )
        ] = False
        small[0] = False
        if not small.any():
            break
        # candidate labels: kept pixels 4-adjacent to a small patch
        pairs = []
        for sa, sb in (
            ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
            ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
            ((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
            ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
        ):
            ca, cb = comp[sa], comp[sb]
            m = small[ca] & ~small[cb]
            pairs.append(ca[m].astype(np.int64) * 32 + lab[sb][m])
        pairs = np.unique(np.concatenate(pairs))
        if not len(pairs):
            break
        # summed score of every label inside every small patch
        sel = small[comp]
        cs = comp[sel].astype(np.int64)
        keys = np.concatenate(
            [cs * 32 + top_lab[j][sel] for j in range(len(top_lab))]
        )
        vals = np.concatenate(
            [top_score[j][sel].astype(np.float64) for j in range(len(top_lab))]
        )
        uk, inv = np.unique(keys, return_inverse=True)
        sums = np.bincount(inv, vals)
        pos = np.searchsorted(uk, pairs)
        pos_ok = (pos < len(uk)) & (uk[np.minimum(pos, len(uk) - 1)] == pairs)
        score = np.where(pos_ok, sums[np.minimum(pos, len(uk) - 1)], 0.0)
        patch, cand = pairs // 32, pairs % 32
        order = np.lexsort((-score, patch))
        first = np.ones(len(order), bool)
        first[1:] = patch[order][1:] != patch[order][:-1]
        new = np.full(len(sizes), -1, np.int64)
        new[patch[order][first]] = cand[order][first]
        target = new[comp]
        upd = sel & (target >= 0)
        lab[upd] = target[upd]
    return lab


def simplify(lab, labels, tolerance_m):
    """Simplifies the outlines of the patches of some labels.

    Args:
        lab: Label map.
        labels: Labels to simplify.
        tolerance_m: Simplification tolerance in m.

    Returns:
        Label map; given-up pixels take the nearest other label.
    """
    import shapely
    from rasterio.features import rasterize
    from rasterio.features import shapes
    from rasterio.transform import Affine
    from shapely.geometry import shape

    sel = np.isin(lab, labels)
    if not sel.any():
        return lab
    geoms, vals = [], []
    for g, v in shapes(
        lab, mask=sel, connectivity=4, transform=Affine.identity()
    ):
        geoms.append(shape(g))
        vals.append(int(v))
    simple = shapely.coverage_simplify(
        np.array(geoms, dtype=object), tolerance_m / PIXEL_M
    )
    drawn = rasterize(
        [(g, v) for g, v in zip(simple, vals) if not g.is_empty],
        out_shape=lab.shape,
        fill=0,
        dtype="uint8",
    )
    out = lab.copy()
    out[sel] = 0  # given up unless drawn again
    out[drawn > 0] = drawn[drawn > 0]
    hole = out == 0
    if hole.any():
        _, (iy, ix) = ndimage.distance_transform_edt(
            hole, return_distances=True, return_indices=True
        )
        out = out[iy, ix]
    return out


def postprocess(res, bias, settings, device="cpu"):
    """Applies all clean-up steps.

    Args:
        res: Summarised prediction (viewer.summarise).
        bias: Biotope bias.
        settings: Dict with smooth_m, min_m2, simplify, tolerance_m.
        device: Torch device.

    Returns:
        Label map (H, W) uint8.
    """
    smooth = float(settings.get("smooth_m") or 0)
    top_lab, top_score = top_labels(res, bias, smooth, device)
    lab = top_lab[0].copy()
    mins = settings.get("min_m2") or {}
    if mins:
        min_px = np.zeros(256, np.int64)
        for k, v in mins.items():
            if v and 0 < int(k) < 256:
                min_px[int(k)] = int(np.ceil(float(v) / PIXEL_M**2))
        if min_px.any():
            lab = remove_small(lab, top_lab, top_score, min_px)
    del top_lab, top_score
    labels = [int(label_id) for label_id in settings.get("simplify") or []]
    tol = float(settings.get("tolerance_m") or 0)
    if labels and tol > 0:
        lab = simplify(lab, labels, tol)
    return lab
