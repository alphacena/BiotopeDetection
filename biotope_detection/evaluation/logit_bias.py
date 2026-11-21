r"""Measures the effect of a bias towards biotope labels.

Adding b to the logits of all biotope labels multiplies their probabilities
by e^b, without retraining. For each bias, biotope recall, precision, the
share of predictions on land use where biotopes can hide unmapped and mean
IoU are measured on the fixed validation crops. Writes results to
<run>/logit_bias/.

Usage:
    python -m biotope_detection.evaluation.logit_bias \
        runs/<run>/checkpoints/best.pt --biases 0,1,2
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

BIO = torch.zeros(dataset.NUM_CLASSES, dtype=torch.bool)
BIO[annotations.BIOTOPE_LABELS] = True


def summary(conf):
    """Summarises biotope detection from a confusion matrix.

    Args:
        conf: Confusion matrix (float).

    Returns:
        Tuple (metrics dict, biotope summary dict).
    """
    m = metrics.metrics_from_confusion(conf)
    bio = np.array(annotations.BIOTOPE_LABELS)
    tp = np.diag(conf)[bio].sum()
    predicted = conf[1:, bio].sum()  # predicted as biotope on scored pixels
    hidden = sum(
        conf[label_id, b]
        for label_id, bs in annotations.HIDDEN_BIOTOPES.items()
        for b in bs
    )
    wrong_biotope = conf[np.ix_(bio, bio)].sum() - tp
    impossible = conf[21, bio].sum() + wrong_biotope
    return m, {
        "biotope_recall": tp / conf[bio, :].sum(),
        "biotope_precision": tp / predicted,
        "hidden": hidden / predicted,
        "impossible": impossible / predicted,
        "biotope_area_ratio": predicted / conf[bio, :].sum(),
    }


def main():
    """Evaluates the checkpoint for every bias and writes results."""
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--biases", default="0,0.5,1,1.5,2,2.5,3")
    p.add_argument("--workers", type=int, default=14)
    args = p.parse_args()
    biases = [float(b) for b in args.biases.split(",")]
    device = "cuda"
    model, mean, std, a, ckpt = model_lib.load_model(args.checkpoint, device)
    samples = dataset.split_samples(
        paths.PROJECT_ROOT / a.dataset, paths.TILES_CSV, a.channels
    )
    x, y = dataset.fixed_crops(
        samples["val"],
        a.val_per_sample,
        seed=1,
        workers=args.workers,
        channels=a.channels,
    )
    bias_vec = BIO.to(device).float()[None, :, None, None]

    confs = [
        torch.zeros(
            dataset.NUM_CLASSES,
            dataset.NUM_CLASSES,
            dtype=torch.long,
            device=device,
        )
        for _ in biases
    ]
    with torch.no_grad():
        for i in range(0, len(x), 32):
            xb = dataset.normalize_and_blank(
                torch.from_numpy(x[i : i + 32]).to(device), mean, std
            )
            yb = torch.from_numpy(y[i : i + 32]).to(device).long()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(
                    xb.contiguous(memory_format=torch.channels_last)
                ).float()
            for b, conf in zip(biases, confs):
                metrics.update_confusion(
                    conf, metrics.predict_labels(logits + b * bias_vec), yb
                )

    rows, per_label = [], {}
    for b, conf in zip(biases, confs):
        m, s = summary(conf.cpu().numpy().astype(np.float64))
        rows.append(
            {
                "bias": b,
                "probability_factor": round(float(np.exp(b)), 2),
                **{k: round(float(v), 4) for k, v in s.items()},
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
        for k in ("recall", "precision", "iou"):
            per_label[f"{k} bias {b}"] = m["per_class"][k][
                annotations.BIOTOPE_LABELS
            ]
        r = rows[-1]
        print(
            f"bias {b:4.1f} (x{r['probability_factor']:5.1f}): biotope recall "
            f"{r['biotope_recall']:.3f}, precision "
            f"{r['biotope_precision']:.3f} (hidden {r['hidden']:.2f}, "
            f"impossible {r['impossible']:.2f}), predicted/"
            f"labelled area {r['biotope_area_ratio']:.2f} | mIoU "
            f"{r['miou']:.3f}, biotope {r['miou_biotope']:.3f}, "
            f"land use {r['miou_landuse']:.3f}",
            flush=True,
        )

    run_dir = pathlib.Path(args.checkpoint).parent.parent
    out = run_dir / "logit_bias"
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)
    pl = pd.DataFrame(
        per_label,
        index=[
            f"{label_id} {annotations.LABELS[label_id][1]}"
            for label_id in annotations.BIOTOPE_LABELS
        ],
    )
    pl.round(4).to_csv(out / "per_label.csv")

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    ax = axes[0]
    for k, lab in (
        ("biotope_recall", "biotope recall (reliable)"),
        ("biotope_precision", "biotope precision against labels (lower bound)"),
        (
            "hidden",
            "share of biotope predictions on land use where it can hide",
        ),
        ("impossible", "share of biotope predictions certainly wrong"),
    ):
        ax.plot(df["bias"], df[k], "o-", label=lab)
    ax.set_xlabel("bias added to biotope logits")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_title("biotope detection")
    ax = axes[1]
    for k in ("miou", "miou_biotope", "miou_landuse"):
        ax.plot(
            df["bias"],
            df[k],
            "o-",
            label=k.replace("miou", "mean IoU").replace("_", " "),
        )
    ax.plot(
        df["bias"],
        df["biotope_area_ratio"] / df["biotope_area_ratio"].max(),
        "k--",
        alpha=0.5,
        label="predicted / labelled biotope area (scaled)",
    )
    ax.set_xlabel("bias added to biotope logits")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_title("against the labels")
    ax = axes[2]
    for label_id in annotations.BIOTOPE_LABELS:
        name = f"{label_id} {annotations.LABELS[label_id][1]}"
        ax.plot(
            df["bias"],
            pl.loc[name, [f"recall bias {b}" for b in biases]],
            "o-",
            ms=3,
            label=name[:32],
        )
    ax.set_xlabel("bias added to biotope logits")
    ax.set_title("recall per biotope")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.suptitle(
        f"{run_dir.name}, epoch {ckpt['epoch']}: logit bias on {len(x)} "
        "validation crops"
    )
    fig.tight_layout()
    fig.savefig(out / "logit_bias.png", dpi=100)
    plt.close(fig)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
