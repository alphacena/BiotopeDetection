r"""Evaluates a checkpoint on the validation or test split.

Uses the same fixed, uniformly placed crops as the validation during training
(test split: other seed). Writes eval_<split>.json and
eval_<split>_confusion.npy into the run folder.

Usage:
    python -m biotope_detection.evaluation.evaluate \
        runs/<run>/checkpoints/best.pt --split test
"""

import argparse
import json
import logging
import pathlib

import numpy as np
import torch

from biotope_detection import annotations
from biotope_detection import model as model_lib
from biotope_detection import paths
from biotope_detection.evaluation import metrics
from biotope_detection.training import dataset
from biotope_detection.training import losses

log = logging.getLogger("evaluate")


def parse_args():
    """Parses the command line.

    Returns:
        argparse.Namespace.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("checkpoint")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--tiles", default=str(paths.TILES_CSV))
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--batch-size", type=int, default=16)
    return p.parse_args()


def main():
    """Evaluates the checkpoint and writes the results next to the run."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True  # Same kernels as in training.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, mean, std, run, ckpt = model_lib.load_model(args.checkpoint, device)
    samples = dataset.split_samples(
        paths.PROJECT_ROOT / run.dataset, args.tiles, run.channels
    )
    x, y = dataset.fixed_crops(
        samples[args.split],
        run.val_per_sample,
        seed=2 if args.split == "test" else 1,
        workers=args.workers,
        channels=run.channels,
    )
    loss_fn = losses.SegLoss(
        run.dice_weight, getattr(run, "partial_weight", 1.0), device
    )
    ce, dice, conf = metrics.evaluate(
        model, x, y, mean, std, device, args.batch_size, loss_fn
    )
    m = metrics.metrics_from_confusion(conf)
    per_class = m.pop("per_class")

    def value(key, label):
        """Per-class value as float, None if undefined."""
        v = per_class[key][label]
        return float(v) if np.isfinite(v) else None

    out = {
        "checkpoint": str(args.checkpoint),
        "epoch": ckpt["epoch"],
        "split": args.split,
        "crops": len(x),
        "ce": ce,
        "dice": dice,
        **m,
        "per_class": {
            name: {
                k: value(k, label)
                for k in ("iou", "precision", "recall", "f1", "support")
            }
            for label, name, *_ in annotations.LABELS[1:]
        },
    }
    run_dir = pathlib.Path(args.checkpoint).parent.parent
    (run_dir / f"eval_{args.split}.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False)
    )
    np.save(run_dir / f"eval_{args.split}_confusion.npy", conf)
    log.info(
        "%s: mIoU %.3f (biotope %.3f, land use %.3f), pixel acc %.3f, "
        "macro F1 %.3f -> %s",
        args.split,
        m["miou"],
        m["miou_biotope"],
        m["miou_landuse"],
        m["pixel_acc"],
        m["macro_f1"],
        run_dir / f"eval_{args.split}.json",
    )


if __name__ == "__main__":
    main()
