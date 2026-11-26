r"""Predicts the label map of whole samples with a trained checkpoint.

Samples are reduced to 0.4 m like in training, mosaicked by position and
predicted with overlapping 512 px windows whose probabilities are blended
(weight highest in the window centre). The mosaic gets ~100 m of context from
neighbouring samples on disk, so there are no seams. Writes prediction.png,
truth.png, rgb.png, comparison and overlay figures and metrics.json to --out.

Usage:
    python -m biotope_detection.inference.predict \
        runs/<run>/checkpoints/best.pt data/reference/* --out <folder>
"""

import argparse
import concurrent.futures
import functools
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch
from PIL import Image

from biotope_detection import annotations
from biotope_detection import grid
from biotope_detection import model as model_lib
from biotope_detection import paths
from biotope_detection.evaluation import metrics as metrics_lib
from biotope_detection.training import dataset

WIN, STRIDE = 512, 256
# px at 0.4 m of context from the neighbouring samples around a predicted mosaic
MARGIN = 256


def window_weight(size):
    """Builds the blending weight of one window.

    Args:
        size: Window size in px.

    Returns:
        Tensor (size, size): 1 in the centre, falling to 0.05 at the edges.
    """
    ramp = np.minimum(np.arange(size) + 1, np.arange(size)[::-1] + 1) / (
        size / 2
    )
    w = np.minimum(np.minimum.outer(ramp, ramp), 1.0)
    return torch.from_numpy(np.clip(w, 0.05, 1).astype(np.float32))


def window_starts(n):
    """Lists window start positions covering a length.

    Args:
        n: Length in px (at least WIN).

    Returns:
        Start positions with step STRIDE, the last one flush with the end.
    """
    return list(range(0, n - WIN, STRIDE)) + [n - WIN]


def _window_probs(model, xb, device, tta):
    """Predicts class probabilities of a batch of windows.

    Args:
        model: Segmentation model.
        xb: Normalised windows (B, C, WIN, WIN).
        device: Torch device.
        tta: Average over the 8 rotations and mirrors.

    Returns:
        Probabilities (B, NUM_CLASSES, WIN, WIN) on the CPU; label 0 gets 0.
    """
    dev = device.type if isinstance(device, torch.device) else device
    out = 0
    for k, flip in (
        [(k, f) for k in range(4) for f in (False, True)]
        if tta
        else [(0, False)]
    ):
        t = torch.rot90(xb, k, (2, 3))
        if flip:
            t = t.flip(3)
        with torch.autocast(dev, dtype=torch.bfloat16):
            logits = model(
                t.contiguous(memory_format=torch.channels_last)
            ).float()
        logits[:, 0] = -1e9  # label 0 (background / ignore) is never predicted
        p = logits.softmax(1)
        if flip:
            p = p.flip(3)
        out = out + torch.rot90(p, -k, (2, 3))
    return (out / (8 if tta else 1)).cpu()


@torch.no_grad()
def class_prob_rows(model, x, mean, std, device, batch=8, tta=False):
    """Predicts class probabilities of an area band by band.

    Only one band of WIN rows is kept in memory, so x can be a whole area.

    Args:
        model: Segmentation model.
        x: Inputs (C, H, W) at 0.4 m, float, not normalised.
        mean: Channel means.
        std: Channel standard deviations.
        device: Torch device.
        batch: Windows per forward pass.
        tta: Test-time augmentation.

    Yields:
        Tuple (y0, y1, probabilities (NUM_CLASSES, y1 - y0, W)).
    """
    _, h, w = x.shape
    ys, xs = window_starts(h), window_starts(w)
    ww = window_weight(WIN)
    buf, wbuf = torch.zeros(dataset.NUM_CLASSES, WIN, w), torch.zeros(WIN, w)
    for i, y in enumerate(ys):
        for k in range(0, len(xs), batch):
            part = xs[k : k + batch]
            xb = torch.stack(
                [x[:, y : y + WIN, x0 : x0 + WIN] for x0 in part]
            ).to(device)
            p = _window_probs(
                model, dataset.normalize_and_blank(xb, mean, std), device, tta
            )
            for x0, pi in zip(part, p):
                buf[:, :, x0 : x0 + WIN] += pi * ww
                wbuf[:, x0 : x0 + WIN] += ww
        n = (
            ys[i + 1] if i + 1 < len(ys) else y + WIN
        ) - y  # rows no later window touches
        yield y, y + n, buf[:, :n] / wbuf[:n]
        buf[:, : WIN - n] = buf[:, n:].clone()
        buf[:, WIN - n :] = 0
        wbuf[: WIN - n] = wbuf[n:].clone()
        wbuf[WIN - n :] = 0


def class_probs(model, x, mean, std, device, batch=8, tta=False):
    """Predicts class probabilities of a whole area.

    Args:
        model: Segmentation model.
        x: Inputs (C, H, W) at 0.4 m.
        mean: Channel means.
        std: Channel standard deviations.
        device: Torch device.
        batch: Windows per forward pass.
        tta: Test-time augmentation.

    Returns:
        Probabilities (NUM_CLASSES, H, W).
    """
    return torch.cat(
        [
            p
            for _, _, p in class_prob_rows(
                model, x, mean, std, device, batch, tta
            )
        ],
        1,
    )


def load_input(sample, channels):
    """Loads a sample at 0.4 m like in training.

    Args:
        sample: Sample folder.
        channels: Channel names.

    Returns:
        Tuple (float inputs (C, h, w), label mask (h, w)).
    """
    x, mask = dataset.load_sample(sample, channels)
    x = torch.nn.functional.avg_pool2d(
        torch.from_numpy(x.astype(np.float32))[None], 2
    )[0]  # 0.4 m, as in training
    return x, mask[::2, ::2]  # nearest label


_INDEX = {}


def sample_index():
    """Indexes all samples on disk by their upper-left corner.

    Returns:
        Dict (east, north) in m -> sample folder (built once).
    """
    if not _INDEX:
        for root in paths.sample_roots():
            if root.exists():
                for d in sorted(root.iterdir()):
                    if (d / "rgb.pgw").exists():
                        t = grid.sample_transform(d / "rgb.pgw")
                        _INDEX.setdefault((round(t.c), round(t.f)), d)
    return _INDEX


def load_neighbour(sample, channels):
    """Loads the input of a neighbouring sample.

    Args:
        sample: Sample folder.
        channels: Channel names.

    Returns:
        Array (C, H, W), or None if a channel is missing there (the caller then
        keeps the mirrored border).
    """
    try:
        return load_input(sample, channels)[0].numpy()
    except (OSError, KeyError, ValueError):
        return None


def context_input(samples, channels, margin=MARGIN, workers=8):
    """Builds the model input of a mosaic with a context border.

    The border comes from neighbouring samples on disk, mirrored where none
    exists.

    Args:
        samples: Sample folders of the mosaic.
        channels: Channel names.
        margin: Border width in px at 0.4 m.
        workers: Loader threads.

    Returns:
        Tensor (C, H + 2 margin, W + 2 margin).
    """
    ts = [grid.sample_transform(pathlib.Path(s) / "rgb.pgw") for s in samples]
    xs = sorted({round(t.c) for t in ts})
    ys = sorted({round(t.f) for t in ts}, reverse=True)
    pos = {
        (ys.index(round(t.f)), xs.index(round(t.c))): pathlib.Path(s)
        for s, t in zip(samples, ts)
    }
    step = (
        xs[1] - xs[0] if len(xs) > 1 else ys[0] - ys[1] if len(ys) > 1 else None
    )
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        core = dict(
            zip(pos, ex.map(lambda s: load_input(s, channels)[0], pos.values()))
        )
        c, bh, bw = next(iter(core.values())).shape
        step = step or round(bw * 0.4)
        m = mosaic(
            [v.permute(1, 2, 0).numpy() for v in core.values()],
            [grid.sample_transform(s / "rgb.pgw") for s in pos.values()],
        ).transpose(2, 0, 1)
        x = np.pad(
            m, ((0, 0), (margin, margin), (margin, margin)), mode="reflect"
        )
        del m
        del core
        index = sample_index()
        rows, cols = len(ys), len(xs)
        need = {}
        for i in range(-1, rows + 1):
            for j in range(-1, cols + 1):
                if (i, j) not in pos:
                    s = index.get((xs[0] + j * step, ys[0] - i * step))
                    if s is not None and all(
                        (s / f).exists() for f in ("rgb.png", "channels.json")
                    ):
                        need[(i, j)] = s
        loaded = ex.map(
            functools.partial(load_neighbour, channels=channels), need.values()
        )
        for (i, j), v in zip(need, loaded):
            if v is None or v.shape != (c, bh, bw):
                continue
            y0, x0 = (
                margin + i * bh,
                margin + j * bw,
            )  # position of the neighbour on the canvas
            ya, yb = max(y0, 0), min(y0 + bh, x.shape[1])
            xa, xb = max(x0, 0), min(x0 + bw, x.shape[2])
            if ya < yb and xa < xb:
                x[:, ya:yb, xa:xb] = v[:, ya - y0 : yb - y0, xa - x0 : xb - x0]
    return torch.from_numpy(x)


def predict_mosaic(
    model,
    samples,
    mean,
    std,
    device,
    channels,
    consume,
    batch=8,
    tta=False,
    margin=MARGIN,
):
    """Predicts a mosaic of samples with context.

    Args:
        model: Segmentation model.
        samples: Sample folders.
        mean: Channel means.
        std: Channel standard deviations.
        device: Torch device.
        channels: Channel names.
        consume: Callback (y0, y1, probabilities) per row band, in mosaic
            coordinates without the margin.
        batch: Windows per forward pass.
        tta: Test-time augmentation.
        margin: Context border in px.

    Returns:
        Tuple (height, width) of the mosaic.
    """
    x = context_input(samples, channels, margin)
    h, w = x.shape[1] - 2 * margin, x.shape[2] - 2 * margin
    for y0, y1, p in class_prob_rows(model, x, mean, std, device, batch, tta):
        a, b = max(y0, margin), min(y1, margin + h)
        if a < b:
            consume(
                a - margin,
                b - margin,
                p[:, a - y0 : b - y0, margin : margin + w],
            )
    return h, w


def apply_bias(log_probs, biotope_bias):
    """Picks labels after adding a bias to the biotope log probabilities.

    Args:
        log_probs: Log probabilities (NUM_CLASSES, H, W).
        biotope_bias: Added to the biotope labels (x e^bias probability).

    Returns:
        Labels (H, W).
    """
    if biotope_bias:
        log_probs = log_probs.clone()
        log_probs[annotations.BIOTOPE_LABELS] += biotope_bias
    return log_probs.argmax(0)


def store_labels(pred, biotope_bias, y0, y1, p):
    """Stores the labels of one row band (predict_mosaic callback).

    Args:
        pred: Label mosaic, written in place.
        biotope_bias: Bias added to the biotope labels.
        y0: First row of the band.
        y1: Row after the band.
        p: Probabilities of the band.
    """
    pred[y0:y1] = apply_bias(p.clamp_min(1e-12).log(), biotope_bias).numpy()


@torch.no_grad()
def predict_samples(
    model,
    samples,
    mean,
    std,
    device,
    channels=dataset.CHANNELS,
    batch=8,
    biotope_bias=0.0,
    tta=False,
):
    """Predicts a mosaic of samples and returns it with truth and image.

    Args:
        model: Segmentation model.
        samples: Sample folders.
        mean: Channel means.
        std: Channel standard deviations.
        device: Torch device.
        channels: Channel names.
        batch: Windows per forward pass.
        biotope_bias: Bias added to the biotope labels.
        tta: Test-time augmentation.

    Returns:
        Tuple (predicted labels, true labels, RGB image), all uint8 at 0.4 m.
    """
    transforms = [
        grid.sample_transform(pathlib.Path(s) / "rgb.pgw") for s in samples
    ]
    rgbs, masks = [], []
    for s in samples:
        x, mask = dataset.load_sample(s, dataset.CHANNELS[:3])
        rgbs.append(
            torch.nn.functional.avg_pool2d(
                torch.from_numpy(x.astype(np.float32))[None], 2
            )[0]
            .permute(1, 2, 0)
            .numpy()
            .astype(np.uint8)
        )
        masks.append(mask[::2, ::2])
    rgb, truth = mosaic(rgbs, transforms), mosaic(masks, transforms)
    pred = np.zeros(truth.shape, np.uint8)
    consume = functools.partial(store_labels, pred, biotope_bias)
    predict_mosaic(
        model, samples, mean, std, device, channels, consume, batch, tta
    )
    return pred, truth, rgb


def mosaic(parts, transforms):
    """Places equally sized arrays by their world file origin.

    Args:
        parts: Arrays of the same shape and resolution.
        transforms: Affine transform of each part.

    Returns:
        Mosaic array.
    """
    xs = sorted({round(t.c) for t in transforms})
    ys = sorted({round(t.f) for t in transforms}, reverse=True)
    h, w = parts[0].shape[:2]
    out = np.zeros(
        (h * len(ys), w * len(xs)) + parts[0].shape[2:], parts[0].dtype
    )
    for a, t in zip(parts, transforms):
        i, j = ys.index(round(t.f)), xs.index(round(t.c))
        out[i * h : (i + 1) * h, j * w : (j + 1) * w] = a
    return out


def metrics(pred, truth):
    """Scores a predicted label map against the truth.

    Args:
        pred: Predicted labels.
        truth: True labels; 0 is not scored.

    Returns:
        Dict with pixel accuracy, mean IoUs and per-label IoU.
    """
    n = dataset.NUM_CLASSES
    valid = truth > 0
    conf = np.bincount(
        truth[valid].astype(int) * n + pred[valid], minlength=n**2
    ).reshape(n, n)
    m = metrics_lib.metrics_from_confusion(conf)
    iou = m.pop("per_class")["iou"]
    m.pop("macro_f1")
    m["per_label"] = {
        f"{label} {annotations.LABELS[label][1]}": {
            "iou": float(iou[label]),
            "pixels": int(conf[label].sum()),
            "predicted": int(conf[:, label].sum()),
        }
        for label in range(1, n)
        if conf[label].sum() or conf[:, label].sum()
    }
    return m


def label_colors():
    """Returns the label colours as float array (256, 3) in 0..1."""
    colors = np.zeros((256, 3), np.float32)
    for label, _, _, color in annotations.LABELS:
        colors[label] = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return colors


def comparison_figure(rgb, truth, pred, out, title):
    """Saves image, truth, prediction and error map side by side.

    Args:
        rgb: Aerial image.
        truth: True labels.
        pred: Predicted labels.
        out: Target PNG.
        title: Figure title.
    """
    colors = label_colors()
    colors[0] = (0.15, 0.15, 0.15)
    diff = np.full(truth.shape + (3,), 0.15)
    diff[(truth > 0) & (truth == pred)] = (0.2, 0.75, 0.3)
    diff[(truth > 0) & (truth != pred)] = (0.9, 0.2, 0.2)
    fig, axes = plt.subplots(2, 2, figsize=(20, 21))
    for ax, img, t in zip(
        axes.flat,
        (rgb, colors[truth], colors[pred], diff),
        (
            "aerial image (DOP20, RGB)",
            "real mask (survey + land use; dark = background / border zone)",
            "model prediction",
            "green = correct, red = wrong, dark = not scored",
        ),
    ):
        ax.imshow(img, interpolation="nearest")
        ax.set_title(t, fontsize=13)
        ax.set_axis_off()
    used = sorted(set(np.unique(truth)) | set(np.unique(pred)) - {0})
    handles = [
        Patch(
            color=colors[label_id],
            label=f"{label_id} {annotations.LABELS[label_id][1]}",
        )
        for label_id in used
        if label_id
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=3, fontsize=12, frameon=False
    )
    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(out, dpi=80)
    plt.close(fig)


def overlay(rgb, labels, alpha=0.45):
    """Draws labels semi-transparently onto the aerial image.

    Args:
        rgb: Aerial image (H, W, 3).
        labels: Labels (H, W); 0 stays transparent.
        alpha: Label opacity.

    Returns:
        uint8 image.
    """
    colors = label_colors() * 255
    a = np.where(labels[..., None] > 0, alpha, 0.0).astype(np.float32)
    return (rgb * (1 - a) + colors[labels] * a).round().astype(np.uint8)


def overlay_figure(rgb, truth, pred, out, title, alpha=0.45):
    """Saves truth and prediction overlays side by side.

    Args:
        rgb: Aerial image.
        truth: True labels.
        pred: Predicted labels.
        out: Target PNG.
        title: Figure title.
        alpha: Label opacity.
    """
    colors = label_colors()
    fig, axes = plt.subplots(1, 2, figsize=(24, 13.5))
    for ax, lab, t in zip(
        axes,
        (truth, pred),
        ("real mask on aerial image", "model prediction on aerial image"),
    ):
        ax.imshow(overlay(rgb, lab, alpha), interpolation="lanczos")
        ax.set_title(t, fontsize=15)
        ax.set_axis_off()
    used = sorted((set(np.unique(truth)) | set(np.unique(pred))) - {0})
    fig.legend(
        handles=[
            Patch(
                color=colors[label_id],
                label=f"{label_id} {annotations.LABELS[label_id][1]}",
            )
            for label_id in used
        ],
        loc="lower center",
        ncol=4,
        fontsize=12,
        frameon=False,
    )
    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    fig.savefig(out, dpi=90)
    plt.close(fig)


def main():
    """Predicts the given samples and writes images and metrics."""
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("samples", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument(
        "--biotope-bias",
        type=float,
        default=0.0,
        help="added to the biotope logits (labels 10-20), see logit_bias.py",
    )
    p.add_argument(
        "--tta",
        action="store_true",
        help="test-time augmentation (8 rotations / mirrors, ~8 x slower)",
    )
    args = p.parse_args()
    plt.rcParams["font.family"] = "DejaVu Sans"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mean, std, run, ckpt = model_lib.load_model(args.checkpoint, device)
    channels = run.channels

    pred, truth, rgb = predict_samples(
        model,
        [pathlib.Path(s) for s in args.samples],
        mean,
        std,
        device,
        channels,
        biotope_bias=args.biotope_bias,
        tta=args.tta,
    )

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pal = annotations.palette(annotations.LABELS)
    for arr, name in ((pred, "prediction.png"), (truth, "truth.png")):
        img = Image.fromarray(arr, mode="P")
        img.putpalette(pal)
        img.save(out / name, optimize=True)
    Image.fromarray(rgb).save(out / "rgb.png")
    m = metrics(pred, truth)
    m["checkpoint"], m["epoch"], m["biotope_bias"] = (
        args.checkpoint,
        ckpt["epoch"],
        args.biotope_bias,
    )
    (out / "metrics.json").write_text(
        json.dumps(m, indent=2, ensure_ascii=False)
    )
    comparison_figure(
        rgb,
        truth,
        pred,
        out / "comparison.png",
        f"{pathlib.Path(args.checkpoint).parent.parent.name}, epoch "
        f"{ckpt['epoch']}"
        f"{f', biotope bias {args.biotope_bias}' if args.biotope_bias else ''}"
        ": pixel accuracy "
        f"{m['pixel_acc']:.3f}, mean IoU {m['miou']:.3f} (biotope "
        f"{m['miou_biotope']:.3f}, "
        f"land use {m['miou_landuse']:.3f})",
    )
    Image.fromarray(overlay(rgb, truth)).save(out / "overlay_truth.png")
    Image.fromarray(overlay(rgb, pred)).save(out / "overlay_prediction.png")
    overlay_figure(
        rgb,
        truth,
        pred,
        out / "overlay.png",
        f"{pathlib.Path(args.checkpoint).parent.parent.name}, epoch "
        f"{ckpt['epoch']}",
    )
    print(
        json.dumps({k: v for k, v in m.items() if k != "per_label"}, indent=1)
    )
    for k, v in m["per_label"].items():
        print(
            f"  {k[:50]:50s} IoU {v['iou']:.2f}  true px {v['pixels']:>8}  "
            f"predicted px {v['predicted']:>8}"
        )


if __name__ == "__main__":
    main()
