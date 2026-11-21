r"""Measures the contribution of each input channel by ablation.

A trained model is evaluated on the fixed validation crops while single
channels or channel groups are blanked (set to their mean) or shuffled
(taken from another crop). The drop in mean IoU is the channel's importance.
Writes results.csv, per_label_iou.csv and plots to <run>/channel_importance/.

Usage:
    python -m biotope_detection.evaluation.channel_importance \
        runs/<run>/checkpoints/best.pt
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from biotope_detection import annotations
from biotope_detection import model as model_lib
from biotope_detection import paths
from biotope_detection.evaluation import metrics
from biotope_detection.training import dataset

GROUPS = {
    "RGB": ["red", "green", "blue"],
    "NIR": ["nir"],
    "terrain": ["dem", "hand", "twi", "veg"],
}


def experiments(channels):
    """Lists the ablation experiments for the channels of a model.

    Args:
        channels: Channel names of the model.

    Returns:
        List of (name, mode, channel indices).
    """
    idx = {c: k for k, c in enumerate(channels)}
    groups = {g: [idx[c] for c in cs if c in idx] for g, cs in GROUPS.items()}
    groups = {g: v for g, v in groups.items() if v}
    exp = [("all channels", "none", [])]
    for mode in ("blank", "shuffle"):
        exp += [
            (f"without {name}", mode, [k]) for k, name in enumerate(channels)
        ]
    for g, v in groups.items():
        if len(v) > 1 or len(groups) > 1:
            exp += [
                (f"without {g}", "blank", v),
                (f"without {g}", "shuffle", v),
            ]
    for (
        g,
        v,
    ) in (
        groups.items()
    ):  # one group kept alone (with two groups the same as removing the other)
        rest = [k for k in range(len(channels)) if k not in v]
        if rest and len(groups) > 2:
            exp.append((f"only {g}", "blank", rest))
    if "twi" in idx and "veg" in idx and len(groups.get("terrain", [])) > 2:
        exp.append(("without twi and veg", "blank", [idx["twi"], idx["veg"]]))
    return exp


@torch.no_grad()
def run(model, x_u8, y, mean, std, mode, channels, device, batch_size=32):
    """Evaluates one ablation experiment.

    Args:
        model: Segmentation model.
        x_u8: uint8 validation inputs.
        y: Validation labels.
        mean: Channel means.
        std: Channel standard deviations.
        mode: "none", "blank" or "shuffle".
        channels: Indices of the removed channels.
        device: Torch device.
        batch_size: Crops per forward pass.

    Returns:
        Metrics dict (metrics_from_confusion).
    """
    conf = torch.zeros(
        dataset.NUM_CLASSES,
        dataset.NUM_CLASSES,
        dtype=torch.long,
        device=device,
    )
    perm = np.random.default_rng(0).permutation(
        len(x_u8)
    )  # shuffle: channel from another crop
    for i in range(0, len(x_u8), batch_size):
        xb = torch.from_numpy(x_u8[i : i + batch_size]).to(device)
        xb = dataset.normalize_and_blank(xb, mean, std)
        if channels and mode == "blank":
            xb[:, channels] = 0
        elif channels and mode == "shuffle":
            other = torch.from_numpy(x_u8[perm[i : i + batch_size]]).to(device)
            other = dataset.normalize_and_blank(other, mean, std)
            xb[:, channels] = other[:, channels]
        xb = xb.contiguous(memory_format=torch.channels_last)
        yb = torch.from_numpy(y[i : i + batch_size]).to(device).long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb)
        metrics.update_confusion(conf, metrics.predict_labels(logits), yb)
    return metrics.metrics_from_confusion(conf.cpu().numpy())


def plots(df, per_label, out, channels, title):
    """Plots the mean IoU changes and the per-label changes.

    Args:
        df: Results per experiment.
        per_label: Per-label IoU per experiment.
        out: Output folder.
        channels: Channel names.
        title: Figure title.
    """
    plt.rcParams["font.family"] = "DejaVu Sans"
    base = df.iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(20, 9), sharey=True)
    d = df.iloc[1:].copy()
    d["label"] = d["experiment"] + " (" + d["mode"] + ")"
    y = np.arange(len(d))
    for ax, col, t in zip(
        axes,
        ("miou", "miou_biotope", "miou_landuse"),
        ("mean IoU, all labels", "mean IoU, biotopes", "mean IoU, land use"),
    ):
        delta = d[col].to_numpy() - base[col]
        ax.barh(y, delta, color=["C3" if v < 0 else "C2" for v in delta])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"{t}\nchange against all channels ({base[col]:.3f})")
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(y, d["label"], fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out / "importance.png", dpi=100)
    plt.close(fig)

    # per label: IoU change when one channel is blanked / shuffled
    cols = [c for c in per_label.columns if c != "all channels (none)"]
    cols = [
        c
        for c in cols
        if c.startswith("without ")
        and any(c.startswith(f"without {n} ") for n in channels)
    ]
    delta = (
        per_label[cols]
        .sub(per_label["all channels (none)"], axis=0)
        .dropna(how="all")
    )
    fig, ax = plt.subplots(figsize=(16, 10))
    lim = np.nanmax(np.abs(delta.to_numpy())) or 1
    im = ax.imshow(
        delta.to_numpy(), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto"
    )
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(len(delta)), delta.index, fontsize=9)
    for i in range(delta.shape[0]):
        for j in range(delta.shape[1]):
            v = delta.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(
        im,
        ax=ax,
        fraction=0.03,
        label="IoU change (red = worse without the channel)",
    )
    ax.set_title(f"{title}: IoU change per label when one channel is removed")
    fig.tight_layout()
    fig.savefig(out / "per_label.png", dpi=100)
    plt.close(fig)


def main():
    """Runs all ablation experiments for each checkpoint."""
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--workers", type=int, default=14)
    args = p.parse_args()
    device = "cuda"
    crops = {}
    for path in args.checkpoints:
        model, mean, std, a, ckpt = model_lib.load_model(path, device)
        key = (a.dataset, a.val_per_sample, ",".join(a.channels))
        if (
            key not in crops
        ):  # the same fixed crops as the validation during training
            samples = dataset.split_samples(
                paths.PROJECT_ROOT / a.dataset, paths.TILES_CSV, a.channels
            )
            crops[key] = dataset.fixed_crops(
                samples["val"],
                a.val_per_sample,
                seed=1,
                workers=args.workers,
                channels=a.channels,
            )
        x, y = crops[key]

        rows, per_label = [], {}
        for name, mode, channels in experiments(a.channels):
            m = run(model, x, y, mean, std, mode, channels, device)
            rows.append(
                {
                    "experiment": name,
                    "mode": mode,
                    "channels": "+".join(a.channels[c] for c in channels),
                    **{
                        k: round(m[k], 4)
                        for k in (
                            "miou",
                            "miou_biotope",
                            "miou_landuse",
                            "pixel_acc",
                        )
                    },
                }
            )
            per_label[f"{name} ({mode})"] = m["per_class"]["iou"]
            print(
                f"{name:34s} {mode:8s} mIoU {m['miou']:.3f}  biotope "
                f"{m['miou_biotope']:.3f}  "
                f"land use {m['miou_landuse']:.3f}  pixel acc "
                f"{m['pixel_acc']:.3f}",
                flush=True,
            )
        run_dir = pathlib.Path(path).parent.parent
        out = run_dir / "channel_importance"
        out.mkdir(exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(out / "results.csv", index=False)
        names = [f"{label_id} {n}" for label_id, n, *_ in annotations.LABELS]
        pl = pd.DataFrame(per_label, index=names).drop(
            index=names[dataset.IGNORE]
        )
        pl = pl[pl.notna().any(axis=1)]
        pl.round(4).to_csv(out / "per_label_iou.csv")
        plots(
            df,
            pl,
            out,
            a.channels,
            f"{run_dir.name}, epoch {ckpt['epoch']}, {len(x)} validation crops",
        )
        print(f"-> {out}\n", flush=True)


if __name__ == "__main__":
    main()
