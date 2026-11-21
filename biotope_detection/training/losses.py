"""Training loss: cross-entropy plus soft Dice, optionally partial-label.

Label 0 (background, border zones) is ignored everywhere.
"""

import torch
import torch.nn.functional as F

from biotope_detection import annotations
from biotope_detection.training import dataset


def dice_from_prob(prob, target, eps=1.0):
    """Soft multiclass Dice loss over the classes present in the batch.

    Args:
        prob: Class probabilities (B, C, H, W).
        target: Labels (B, H, W); label 0 is ignored.
        eps: Smoothing term.

    Returns:
        Scalar loss (1 - mean Dice).
    """
    valid = (target != dataset.IGNORE).unsqueeze(1)
    prob = prob * valid
    onehot = F.one_hot(target, dataset.NUM_CLASSES).permute(0, 3, 1, 2)
    onehot = onehot.float() * valid
    inter = (prob * onehot).sum((0, 2, 3))
    union = prob.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    present = onehot.sum((0, 2, 3)) > 0
    present[dataset.IGNORE] = False
    dice = (2 * inter + eps) / (union + eps)
    if not present.any():
        return prob.sum() * 0
    return 1 - dice[present].mean()


def dice_loss(logits, target, eps=1.0):
    """Soft multiclass Dice loss computed from logits.

    Args:
        logits: Model output (B, C, H, W).
        target: Labels (B, H, W); label 0 is ignored.
        eps: Smoothing term.

    Returns:
        Scalar loss.
    """
    return dice_from_prob(logits.float().softmax(1), target, eps)


class SegLoss:
    """Cross-entropy + dice_weight * Dice, optionally partial-label.

    The biotope survey is incomplete, so a pixel labelled with a land use
    (e.g. Grünland) may be an unmapped biotope (annotations.HIDDEN_BIOTOPES).
    With partial_weight w < 1, on such pixels the probability of these
    biotopes counts as (1 - w) correct:
    p'(land use) = p(land use) + (1 - w) * sum p(hidden biotopes).
    """

    def __init__(self, dice_weight=1.0, partial_weight=1.0, device="cuda"):
        """Initialises the loss.

        Args:
            dice_weight: Weight of the Dice term.
            partial_weight: 1 = normal loss, 0 = hidden biotopes cost nothing.
            device: Device of the folding tables.
        """
        self.dice_weight = dice_weight
        self.partial = partial_weight < 1
        if self.partial:
            n = dataset.NUM_CLASSES
            # Row: target label; column: probability share moved to it.
            fold = torch.zeros(n, n)
            for label, biotopes in annotations.HIDDEN_BIOTOPES.items():
                fold[label, biotopes] = 1 - partial_weight
            log_fold = torch.where(
                fold > 0, fold.clamp_min(1e-12).log(), torch.tensor(-torch.inf)
            )
            log_fold.fill_diagonal_(0)
            self.fold, self.log_fold = fold.to(device), log_fold.to(device)

    def __call__(self, logits, y):
        """Computes the loss.

        Args:
            logits: Model output (B, C, H, W).
            y: Labels (B, H, W).

        Returns:
            Tuple (total loss, cross-entropy, Dice loss).
        """
        logits = logits.float()
        if not self.partial:
            ce = F.cross_entropy(logits, y, ignore_index=dataset.IGNORE)
            return self._total(ce, dice_loss(logits, y))
        valid = y != dataset.IGNORE
        logp = logits.log_softmax(1)
        # -log p'(target) = -logsumexp(log p + log share).
        nll = -(logp + self.log_fold[y].permute(0, 3, 1, 2)).logsumexp(1)
        ce = nll[valid].mean() if valid.any() else logits.sum() * 0
        prob = logp.exp()
        f = self.fold[y].permute(0, 3, 1, 2)
        moved = (prob * f).sum(1)
        prob = (prob * (1 - f)).scatter_add(
            1, y.unsqueeze(1), moved.unsqueeze(1)
        )
        return self._total(ce, dice_from_prob(prob, y))

    def _total(self, ce, dice):
        """Combines the two loss terms.

        Args:
            ce: Cross-entropy.
            dice: Dice loss.

        Returns:
            Tuple (total loss, cross-entropy, Dice loss).
        """
        return ce + self.dice_weight * dice, ce, dice
