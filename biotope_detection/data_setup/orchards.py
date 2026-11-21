"""Derives orchard labels (Streuobstwiese) from the LUBW orchard tree survey.

Fruit trees (LUBW Streuobsterhebung, ~4.4 M points) are grouped; groups with
enough trees, area and a wide core count as orchards. Their outlines are
snapped to ALKIS parcels and rasterised per sample over meadow and field land
use, never over mapped biotopes, settlement, forest or water. Small leftover
regions are removed per 2 km tile. Output in data/orchard_labels/:
orchards.gpkg and masks/<sample>.png (255 = no label). Training applies the
masks before the hand labels.

Usage:
    python -m biotope_detection.data_setup.orchards [--workers 8]
"""

import argparse
import concurrent.futures
import os
import pathlib
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from PIL import Image
from rasterio.features import rasterize
from scipy import ndimage

from biotope_detection import annotations
from biotope_detection import grid
from biotope_detection import paths

DIR = paths.DATA_DIR / "orchard_labels"
MASKS = DIR / "masks"
VERSION = DIR / "version.txt"
TREES = paths.TREES_SHP
NO_LABEL = 255
GROUP_RADIUS, SHRINK, CORE = 12.0, 5.0, 10.0  # grouping and the row filter
CLOSE, REACH, MAX_HOLE = 18.0, 10.0, 5000.0  # generous outline
MIN_TREES, MIN_AREA = 10, 1500.0
MIN_REGION = 1000.0  # m2, cleanup
EXCLUDE_DISTANCE = 6.0
MARGIN = 150.0  # m around a tile (groups are complete unless larger than this)
STREUOBSTWIESE, STREUOBSTACKER = 3, 4
# Source land use ids (annotations.CLASSES) under orchards: Grünland,
# Streuobstwiese, Brachland, Landwirtschaft, Unland.
TO_WIESE = [
    2,
    3,
    8,
    9,
    18,
]
TO_ACKER = [1, 4]  # Ackerland, Streuobstacker
EXCLUDED = [5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24]
PARCELS = paths.PARCEL_DIR  # ALKIS parcels (alkis_extras.py)
# parcels covered at least this much by an orchard outline become orchard
# completely
PARCEL_SHARE = 0.5


# ---------------------------------------------------------------- reading
# (training and viewer)


def apply_to_mask(sample, mask):
    """Applies the orchard labels of a sample to a mask.

    Args:
        sample: Sample folder.
        mask: Label mask, full or strided resolution.

    Returns:
        Mask with orchard labels where present.
    """
    path = MASKS / f"{pathlib.Path(sample).name}.png"
    if not path.exists():
        return mask
    with Image.open(path) as im:
        m = np.asarray(im)
    if m.shape != mask.shape:
        m = m[:: m.shape[0] // mask.shape[0], :: m.shape[1] // mask.shape[1]]
    return np.where(m != NO_LABEL, m, mask)


def signature():
    """Returns the version of the orchard labels, for cache invalidation."""
    return VERSION.read_text().strip() if VERSION.exists() else ""


# ---------------------------------------------------------------- building


def load_trees(path):
    """Loads the tree points, cached as npz.

    Args:
        path: Tree survey shapefile.

    Returns:
        Tuple (x, y) arrays in EPSG:25832.
    """
    cache = DIR / "trees.npz"
    if (
        cache.exists()
        and cache.stat().st_mtime > pathlib.Path(path).stat().st_mtime
    ):
        z = np.load(cache)
        return z["x"], z["y"]
    df = pyogrio.read_dataframe(path, columns=[])
    x, y = df.geometry.x.to_numpy(), df.geometry.y.to_numpy()
    DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, x=x, y=y)
    return x, y


def tile_orchards(args):
    """Computes the orchard outlines of one 2 km tile.

    Args:
        args: Tuple ((e, n), tree x, tree y, parcel GeoPackages).

    Returns:
        List of (outline clipped to the tile, number of trees, group area).
    """
    (e, n), x, y, parcel_files = args
    x0, y0 = e * 1000.0, n * 1000.0
    tile = shapely.box(x0, y0, x0 + 2000, y0 + 2000)
    if len(x) < MIN_TREES:
        return []
    pts = shapely.points(x, y)
    groups = shapely.get_parts(
        shapely.union_all(shapely.buffer(pts, GROUP_RADIUS, quad_segs=4))
    )
    tree = shapely.STRtree(pts)
    keep = []  # trees of the groups that count as orchard
    for g in groups:
        idx = tree.query(g, predicate="contains")
        if len(idx) < MIN_TREES:
            continue
        tight = shapely.buffer(g, -SHRINK, quad_segs=4)
        if any(
            p.area >= MIN_AREA and not shapely.buffer(p, -CORE).is_empty
            for p in shapely.get_parts(tight)
        ):
            keep.append(idx)
    if not keep:
        return []
    kept = pts[np.concatenate(keep)]
    merged = shapely.union_all(shapely.buffer(kept, CLOSE, quad_segs=8))
    outline = shapely.buffer(merged, -(CLOSE - REACH), quad_segs=8)
    filled = []
    for part in shapely.get_parts(outline):
        holes = [
            r for r in part.interiors if shapely.Polygon(r).area > MAX_HOLE
        ]  # small holes filled
        filled.append(shapely.Polygon(part.exterior, holes))
    outline = shapely.union_all(filled)
    if parcel_files:  # snap to parcels
        b = outline.bounds
        frames = [gpd.read_file(f, bbox=b) for f in parcel_files]
        frames = [f for f in frames if not f.empty]
        if frames:
            parcels = shapely.make_valid(
                pd.concat(frames, ignore_index=True).geometry.values
            )
            parcels = parcels[shapely.intersects(parcels, outline)]
            cover = shapely.intersection(parcels, outline)
            share = shapely.area(cover) / np.maximum(
                shapely.area(parcels), 1e-9
            )
            pieces = np.where(share >= PARCEL_SHARE, parcels, cover)
            outline = shapely.union_all(
                np.concatenate(
                    [
                        pieces,
                        [
                            shapely.difference(
                                outline, shapely.union_all(parcels)
                            )
                        ],
                    ]
                )
            )
    out = []
    for part in shapely.get_parts(outline):
        if part.geom_type != "Polygon" or part.area < MIN_AREA:
            continue
        clipped = shapely.intersection(part, tile)
        if not clipped.is_empty:
            out.append(
                (
                    clipped,
                    int(
                        len(
                            shapely.STRtree(kept).query(
                                part, predicate="contains"
                            )
                        )
                    ),
                    float(part.area),
                )
            )
    return out


def sample_labels(sample, polys, split_acker):
    """Rasterises the orchard labels of one sample before cleanup.

    Args:
        sample: Sample folder.
        polys: Orchard outlines.
        split_acker: Label Ackerland under orchards as Streuobstacker.

    Returns:
        uint8 labels (NO_LABEL elsewhere), or None if empty.
    """
    sample = pathlib.Path(sample)
    with Image.open(sample / "mask_landuse.png") as im:
        lu = np.asarray(im)
    with Image.open(sample / "mask_biotope.png") as im:
        bio = np.asarray(im)
    transform = grid.sample_transform(sample / "rgb.pgw")
    ids = rasterize(
        [(p, i + 1) for i, p in enumerate(polys)],
        out_shape=lu.shape,
        transform=transform,
        fill=0,
        dtype="int32",
    )
    inside = ids > 0
    if not inside.any():
        return None
    biotope = (bio > 0) & ~np.isin(bio, annotations.UNDRAWN_BIOTOPES)
    labels = np.full(lu.shape, NO_LABEL, np.uint8)
    wiese = inside & ~biotope & np.isin(lu, TO_WIESE)
    acker = inside & ~biotope & np.isin(lu, TO_ACKER)
    labels[wiese] = STREUOBSTWIESE
    labels[acker] = STREUOBSTACKER if split_acker else STREUOBSTWIESE
    # border zones: only away from excluded land use; type of the polygon's
    # majority
    px = round(EXCLUDE_DISTANCE / transform.a)
    near_excluded = (
        ndimage.maximum_filter(
            np.isin(lu, EXCLUDED).astype(np.uint8), size=2 * px + 1
        )
        > 0
    )
    border = inside & ~biotope & (lu == 0) & ~near_excluded
    if border.any():
        n_w = np.bincount(ids[wiese], minlength=len(polys) + 1)
        n_a = np.bincount(ids[acker], minlength=len(polys) + 1)
        kind = np.where(
            (n_a > n_w) & split_acker, STREUOBSTACKER, STREUOBSTWIESE
        ).astype(np.uint8)
        has = (
            n_w + n_a
        ) > 0  # polygons without any meadow/field pixel give no border labels
        b = border & has[ids]
        labels[b] = kind[ids[b]]
    return labels if (labels != NO_LABEL).any() else None


def tile_labels(args):
    """Writes the cleaned orchard masks of the samples of one tile.

    Args:
        args: Tuple ((e, n), samples, outlines, tree x, tree y, split_acker).

    Returns:
        Tuple (samples, orchard pixels, pixels removed by the cleanup).
    """
    (e, n), samples, polys, tx, ty, split_acker = args
    parts = {}
    for s in samples:
        lab = sample_labels(s, polys, split_acker)
        if lab is not None:
            t = grid.sample_transform(pathlib.Path(s) / "rgb.pgw")
            parts[s] = (
                lab,
                round((t.c - e * 1000) / 1000),
                round(((n + 2) * 1000 - t.f) / 1000),
                t.a,
            )
    if not parts:
        return len(samples), 0, 0
    res = next(iter(parts.values()))[3]
    h = w = round(
        1000 / res
    )  # 1 km cell; a few samples have one pixel more, cut here and kept as is
    canvas = np.full((2 * h, 2 * w), NO_LABEL, np.uint8)
    for lab, col, row, _ in parts.values():
        canvas[row * h : (row + 1) * h, col * w : (col + 1) * w] = lab[:h, :w]
    comp, k = ndimage.label(canvas != NO_LABEL, structure=np.ones((3, 3), bool))
    size = np.bincount(comp.ravel(), minlength=k + 1)
    cols = ((tx - e * 1000) / res).astype(int)
    rows = (((n + 2) * 1000 - ty) / res).astype(int)
    ok = (rows >= 0) & (rows < 2 * h) & (cols >= 0) & (cols < 2 * w)
    has_tree = np.zeros(k + 1, bool)
    has_tree[comp[rows[ok], cols[ok]]] = True
    keep = (size >= MIN_REGION / res**2) & has_tree
    keep[0] = False
    before = int(size[1:].sum())
    canvas[~keep[comp]] = NO_LABEL
    del comp
    total = 0
    pal = annotations.palette(annotations.LABELS)
    for s, (orig, col, row, _) in parts.items():
        lab = orig.copy()
        lab[:h, :w] = canvas[row * h : (row + 1) * h, col * w : (col + 1) * w]
        npx = int((lab != NO_LABEL).sum())
        if not npx:
            continue
        total += npx
        out = MASKS / f"{pathlib.Path(s).name}.png"
        img = Image.fromarray(np.ascontiguousarray(lab), mode="P")
        img.putpalette(pal)
        tmp = out.with_name(out.name + ".part.png")
        img.save(tmp, compress_level=3)
        os.replace(tmp, out)
    return len(samples), total, before - total


def main():
    """Builds the orchard outlines and masks for all samples."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--trees", default=str(TREES))
    p.add_argument("--workers", type=int, default=8, help="~1.5 GB memory each")
    p.add_argument(
        "--split-acker",
        action="store_true",
        help="Ackerland under orchards -> Streuobstacker (4)",
    )
    p.add_argument(
        "--datasets", nargs="+", default=[str(d) for d in paths.sample_roots()]
    )
    a = p.parse_args()
    t0 = time.time()
    samples = [
        s
        for d in a.datasets
        for s in pathlib.Path(d).iterdir()
        if (s / "mask_landuse.png").exists()
        and (s / "mask_biotope.png").exists()
        and (s / "rgb.pgw").exists()
    ]
    tiles = sorted({grid.tile_of(s) for s in samples})
    x, y = load_trees(a.trees)
    print(
        f"{len(x)} trees, {len(samples)} samples in {len(tiles)} tiles "
        f"({time.time() - t0:.0f} s)",
        flush=True,
    )

    order = np.lexsort((y, x))
    xs, ys = x[order], y[order]
    jobs, trees_of = [], {}
    for e, n in tiles:
        lo, hi = np.searchsorted(
            xs, [e * 1000 - MARGIN, e * 1000 + 2000 + MARGIN]
        )
        sel = (ys[lo:hi] >= n * 1000 - MARGIN) & (
            ys[lo:hi] <= n * 1000 + 2000 + MARGIN
        )
        pf = (
            annotations.gpkgs_in(
                PARCELS,
                (
                    e * 1000 - MARGIN,
                    n * 1000 - MARGIN,
                    e * 1000 + 2000 + MARGIN,
                    n * 1000 + 2000 + MARGIN,
                ),
            )
            if PARCELS.exists()
            else []
        )
        jobs.append(((e, n), xs[lo:hi][sel], ys[lo:hi][sel], pf))
        trees_of[(e, n)] = jobs[-1][1:3]
    with concurrent.futures.ProcessPoolExecutor(a.workers) as ex:
        per_tile = dict(zip(tiles, ex.map(tile_orchards, jobs, chunksize=4)))
    rows = [
        (g, k, ar, f"{e}_{n}")
        for (e, n), lst in per_tile.items()
        for g, k, ar in lst
    ]
    gdf = gpd.GeoDataFrame(
        {
            "n_trees": [r[1] for r in rows],
            "group_area_m2": [round(r[2]) for r in rows],
            "tile": [r[3] for r in rows],
        },
        geometry=[r[0] for r in rows],
        crs="EPSG:25832",
    )
    DIR.mkdir(parents=True, exist_ok=True)
    gdf.to_file(DIR / "orchards.gpkg", driver="GPKG")
    print(
        f"{len(gdf)} orchard outlines, {gdf.area.sum() / 1e4:.0f} ha in "
        f"{gdf.tile.nunique()} tiles "
        f"({time.time() - t0:.0f} s)",
        flush=True,
    )

    MASKS.mkdir(parents=True, exist_ok=True)
    for old in MASKS.glob("*.png"):
        old.unlink()
    # (dataset folder, tile) -> samples: the same place in two datasets is
    # handled separately
    groups = {}
    for s in samples:
        if per_tile.get(grid.tile_of(s)):
            groups.setdefault((s.parent, grid.tile_of(s)), []).append(str(s))
    work = [
        (
            tile,
            ss,
            [g for g, _, _ in per_tile[tile]],
            *trees_of[tile],
            a.split_acker,
        )
        for (_, tile), ss in groups.items()
    ]
    total = removed = done = 0
    with concurrent.futures.ProcessPoolExecutor(a.workers) as ex:
        for i, (ns, npx, rm) in enumerate(
            ex.map(tile_labels, work, chunksize=1)
        ):
            total, removed, done = total + npx, removed + rm, done + ns
            if (i + 1) % 200 == 0:
                print(
                    f"  {i + 1}/{len(work)} tiles ({time.time() - t0:.0f} s)",
                    flush=True,
                )
    print(
        f"cleanup removed {removed * 0.04 / 1e4:.0f} ha in regions < "
        f"{MIN_REGION:.0f} m2 or without a tree",
        flush=True,
    )
    VERSION.write_text(
        f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {len(gdf)} outlines "
        f"split_acker={a.split_acker}\n"
    )
    n_masks = len(list(MASKS.glob("*.png")))
    print(
        f"orchard labels in {n_masks} samples, {total * 0.04 / 1e4:.0f} ha at "
        f"0.2 m ({time.time() - t0:.0f} s)"
    )


if __name__ == "__main__":
    main()
