"""Plots and compares training runs.

Writes curves.png (losses, mean IoU, accuracy, learning rate, throughput),
classes_<run>.png (per-label IoU, precision, recall of the best epoch),
confusion_<run>.png and summary.csv to --out.

Usage:
    python -m biotope_detection.training.plot_runs [runs/<run> ...]
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from biotope_detection import paths

SETTINGS = [
    "encoder",
    "channels",
    "blank",
    "epochs",
    "epoch_crops",
    "batch_size",
    "lr",
    "balance_power",
    "partial_weight",
    "init",
    "dice_weight",
]


def load_run(run):
    """Loads the config and CSV logs of a run.

    Args:
        run: Run folder.

    Returns:
        Dict with name, dir, cfg, epochs, steps and classes.
    """
    run = pathlib.Path(run)
    cfg = json.loads((run / "config.json").read_text())
    return {
        "name": run.name,
        "dir": run,
        "cfg": cfg["args"],
        "epochs": pd.read_csv(run / "epochs.csv")
        if (run / "epochs.csv").exists()
        else pd.DataFrame(),
        "steps": pd.read_csv(run / "steps.csv")
        if (run / "steps.csv").exists()
        else pd.DataFrame(),
        "classes": pd.read_csv(run / "classes.csv")
        if (run / "classes.csv").exists()
        else pd.DataFrame(),
    }


def plot_curves(runs, out):
    """Plots the epoch and step curves of runs.

    Args:
        runs: Loaded runs (load_run).
        out: Output folder.
    """
    panels = [
        ("loss", ["train_loss", "val_loss"]),
        ("mean IoU", ["miou", "miou_biotope", "miou_landuse"]),
        ("pixel accuracy / macro F1", ["pixel_acc", "macro_f1"]),
        ("learning rate", ["lr"]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    styles = {
        "train_loss": "--",
        "val_loss": "-",
        "miou": "-",
        "miou_biotope": "--",
        "miou_landuse": ":",
        "pixel_acc": "-",
        "macro_f1": "--",
        "lr": "-",
    }
    for ax, (title, cols) in zip(axes.flat, panels):
        for k, r in enumerate(runs):
            e = r["epochs"]
            if e.empty:
                continue
            for col in cols:
                ax.plot(
                    e["epoch"],
                    e[col].astype(float),
                    styles[col],
                    color=f"C{k}",
                    label=f"{r['name']}: {col}",
                )
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    for ax, col, title in (
        (axes[1, 1], "loss", "training loss per logged step"),
        (axes[1, 2], "crops_per_s", "throughput (crops/s)"),
    ):
        for k, r in enumerate(runs):
            s = r["steps"]
            if not s.empty:
                ax.plot(
                    s["step"], s[col], color=f"C{k}", alpha=0.8, label=r["name"]
                )
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=110)
    plt.close(fig)


def best_epoch(r):
    """Finds the epoch with the best validation mean IoU.

    Args:
        r: Loaded run.

    Returns:
        Epoch number, or None without epochs.
    """
    e = r["epochs"]
    return int(e.loc[e["miou"].idxmax(), "epoch"]) if not e.empty else None


def plot_classes(r, out):
    """Plots per-label metrics of the best epoch.

    Args:
        r: Loaded run.
        out: Output folder.
    """
    ep = best_epoch(r)
    c = r["classes"]
    if ep is None or c.empty:
        return
    c = c[c["epoch"] == ep]
    y = np.arange(len(c))
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(16, 10),
        gridspec_kw={"width_ratios": [3, 1]},
        sharey=True,
    )
    for off, col in ((-0.25, "iou"), (0, "precision"), (0.25, "recall")):
        a.barh(y + off, c[col].fillna(0), height=0.25, label=col)
    a.set_yticks(
        y,
        [f"{label_id} {n[:40]}" for label_id, n in zip(c["label"], c["name"])],
        fontsize=8,
    )
    a.invert_yaxis()
    a.set_xlim(0, 1)
    a.grid(axis="x", alpha=0.3)
    a.legend()
    a.set_title(f"{r['name']}: best epoch {ep}")
    val_share = c["val_pixels"] / c["val_pixels"].sum()
    b.barh(y - 0.2, val_share * 100, height=0.4, label="val pixels")
    b.barh(
        y + 0.2,
        c["train_share"] * 100,
        height=0.4,
        label="sampled train pixels",
    )
    b.set_xlabel("% of pixels")
    b.grid(axis="x", alpha=0.3)
    b.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"classes_{r['name']}.png", dpi=110)
    plt.close(fig)


def plot_confusion(r, out):
    """Plots the row-normalised confusion matrix of the best epoch.

    Args:
        r: Loaded run.
        out: Output folder.
    """
    ep = best_epoch(r)
    path = r["dir"] / "confusion" / f"epoch_{ep:03d}.npy" if ep else None
    if not path or not path.exists():
        return
    conf = np.load(path).astype(float)[1:, 1:]  # label 0 is ignored
    with np.errstate(invalid="ignore"):
        norm = conf / conf.sum(1, keepdims=True)
    names = [
        f"{label_id} {n[:25]}"
        for label_id, n in r["classes"]
        .query("epoch == @ep")[["label", "name"]]
        .values
    ]
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(np.nan_to_num(norm), cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{r['name']}: val confusion, epoch {ep} (rows sum to 1)")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(out / f"confusion_{r['name']}.png", dpi=110)
    plt.close(fig)


def main():
    """Plots the given or all runs and writes summary.csv."""
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*")
    p.add_argument("--out", default=str(paths.RUNS_DIR / "plots"))
    args = p.parse_args()
    dirs = args.runs or sorted(
        d for d in paths.RUNS_DIR.iterdir() if (d / "config.json").exists()
    )
    runs = [load_run(d) for d in dirs]
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plot_curves(runs, out)
    rows = []
    for r in runs:
        plot_classes(r, out)
        plot_confusion(r, out)
        e, ep = r["epochs"], best_epoch(r)
        best = e[e["epoch"] == ep].iloc[0] if ep else {}
        rows.append(
            {
                "run": r["name"],
                "epochs_done": len(e),
                "best_epoch": ep,
                **{
                    k: best.get(k)
                    for k in (
                        "miou",
                        "miou_biotope",
                        "miou_landuse",
                        "pixel_acc",
                        "macro_f1",
                        "val_loss",
                    )
                },
                **{k: r["cfg"].get(k) for k in SETTINGS},
            }
        )
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    print(
        pd.DataFrame(rows)[
            [
                "run",
                "epochs_done",
                "best_epoch",
                "miou",
                "miou_biotope",
                "miou_landuse",
            ]
        ].to_string(index=False)
    )
    print(f"plots in {out}")


if __name__ == "__main__":
    main()
