"""Validation metrics: confusion matrix, IoU, precision, recall and F1.

Label 0 (background, border zones) is never predicted and never scored.
"""

import numpy as np
import torch

from biotope_detection import annotations
from biotope_detection.training import dataset
from biotope_detection.training import losses

LANDUSE_LABELS = [
    label
    for label in range(1, dataset.NUM_CLASSES)
    if label not in annotations.BIOTOPE_LABELS
]


def predict_labels(logits):
    """Picks the most likely real label per pixel.

    Args:
        logits: Model output (B, C, H, W).

    Returns:
        Labels (B, H, W); label 0 is excluded.
    """
    logits = logits.clone()
    logits[:, dataset.IGNORE] = -torch.inf
    return logits.argmax(1)


def update_confusion(conf, pred, target):
    """Adds a batch to a confusion matrix in place.

    Args:
        conf: Long tensor (C, C), rows = true, columns = predicted.
        pred: Predicted labels.
        target: True labels; label 0 pixels are skipped.
    """
    n = dataset.NUM_CLASSES
    valid = target != dataset.IGNORE
    idx = target[valid] * n + pred[valid]
    conf += torch.bincount(idx, minlength=n**2).reshape(n, n)


def finite_or_none(v):
    """Converts a metric to float, None if undefined.

    Args:
        v: Metric value or None.

    Returns:
        Float, or None for None, NaN and infinite values.
    """
    return None if v is None or not np.isfinite(v) else float(v)


def mean_iou(iou, present, labels):
    """Mean IoU over the given labels present in the data.

    Args:
        iou: IoU per label.
        present: Boolean per label, True if it occurs in the data.
        labels: Labels to average over.

    Returns:
        Mean IoU, NaN if none of the labels is present.
    """
    sel = [label for label in labels if present[label]]
    return float(np.nanmean(iou[sel])) if sel else float("nan")


def metrics_from_confusion(conf):
    """Computes summary and per-class metrics.

    Args:
        conf: Confusion matrix (C, C) as numpy array.

    Returns:
        Dict with pixel_acc, miou, miou_biotope, miou_landuse, macro_f1 and
        per_class (iou, precision, recall, f1, support arrays).
    """
    conf = conf.astype(np.float64)
    tp = np.diag(conf)
    true, pred = conf.sum(1), conf.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = tp / (true + pred - tp)
        precision = tp / pred
        recall = tp / true
        f1 = 2 * precision * recall / (precision + recall)
    present = true > 0
    present[dataset.IGNORE] = False
    macro_f1 = float("nan")
    if present.any():
        macro_f1 = float(np.nanmean(np.nan_to_num(f1[present])))
    return {
        "pixel_acc": float(tp[1:].sum() / max(1, true[1:].sum())),
        "miou": mean_iou(iou, present, range(1, dataset.NUM_CLASSES)),
        "miou_biotope": mean_iou(iou, present, annotations.BIOTOPE_LABELS),
        "miou_landuse": mean_iou(iou, present, LANDUSE_LABELS),
        "macro_f1": macro_f1,
        "per_class": {
            "iou": iou,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": true,
        },
    }


@torch.no_grad()
def evaluate(model, x_u8, y, mean, std, device, batch_size, loss_fn=None):
    """Runs a model over fixed crops.

    Args:
        model: Segmentation model.
        x_u8: Inputs, uint8 (N, C, H, W).
        y: Labels (N, H, W).
        mean: Channel means (tensor on device).
        std: Channel standard deviations (tensor on device).
        device: Torch device.
        batch_size: Crops per forward pass.
        loss_fn: Loss, default plain cross-entropy + Dice.

    Returns:
        Tuple (mean cross-entropy, mean Dice loss, confusion matrix).
    """
    loss_fn = loss_fn or losses.SegLoss(device=device)
    model.eval()
    n = dataset.NUM_CLASSES
    conf = torch.zeros(n, n, dtype=torch.long, device=device)
    ce_sum = dice_sum = 0.0
    for i in range(0, len(x_u8), batch_size):
        xb = torch.from_numpy(x_u8[i : i + batch_size]).to(device)
        xb = dataset.normalize_and_blank(xb, mean, std)
        xb = xb.contiguous(memory_format=torch.channels_last)
        yb = torch.from_numpy(y[i : i + batch_size]).to(device).long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb)
        _, ce, dice = loss_fn(logits, yb)
        ce_sum += ce.item() * len(xb)
        dice_sum += dice.item() * len(xb)
        update_confusion(conf, predict_labels(logits), yb)
    model.train()
    return ce_sum / len(x_u8), dice_sum / len(x_u8), conf.cpu().numpy()
