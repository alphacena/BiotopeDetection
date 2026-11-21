"""Training data: class-balanced, augmented crops from the prepared samples.

A sample (data/dataset/<name>/) holds 8 input channels and mask.png at 0.2 m.
Masks are read with read_mask(): mask.png plus label rules, orchard labels and
hand labels. A crop is a 1024 px window (204.8 m) reduced to 512 px (0.4 m).
Loader workers keep a pool of decoded samples and cut many crops from each;
reduction, augmentation and normalisation run batched on the GPU
(gpu_prepare). Crops are centred on classes drawn with probability
~ frequency ** balance_power, so rare biotopes are seen often enough.
"""

import concurrent.futures
import hashlib
import json
import math
import pathlib

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from biotope_detection import annotations
from biotope_detection import grid
from biotope_detection import manual_labels
from biotope_detection import paths
from biotope_detection.data_setup import orchards

EMPTY_SIGNATURE = hashlib.sha1().hexdigest()  # no hand labels
# change when label_rules changes (invalidates the class index cache)
RULES_VERSION = "vineyard17to5"
WEINGARTEN_SOURCE, WEINGARTEN, TROCKENMAUERN = (
    6,
    5,
    17,
)  # ALKIS land use id (annotations.CLASSES), training labels
CHANNELS = [
    "red",
    "green",
    "blue",
    "nir",
    "dem",
    "hand",
    "twi",
    "veg",
]  # all channels of a sample
SOURCE = {
    "red": ("rgb.png", 0),
    "green": ("rgb.png", 1),
    "blue": ("rgb.png", 2),
    "nir": ("nir.png", None),
    "dem": ("dem.png", None),
    "hand": ("hand.png", None),
    "twi": ("twi.png", None),
    "veg": ("veg.png", None),
}
IMAGE = [
    "red",
    "green",
    "blue",
    "nir",
]  # photometric augmentation; they come first in CHANNELS order
NUM_CLASSES = len(annotations.LABELS)  # 22 labels, label 0 = ignore
IGNORE = 0
CELL = 125  # px, class index grid cell (25 m)
CROP, SIZE = 1024, 512


def label_rules(sample, mask):
    """Applies fixed corrections to an original mask.

    Hohlwege/Trockenmauern (17) inside ALKIS Weingarten become Weingarten (5):
    the survey outlines whole terraced vineyards as dry-stone wall biotopes.

    Args:
        sample: Sample folder.
        mask: Training mask.

    Returns:
        Corrected mask.
    """
    hit = mask == TROCKENMAUERN
    if not hit.any():
        return mask
    with Image.open(pathlib.Path(sample) / "mask_landuse.png") as im:
        lu = np.asarray(im)
    if lu.shape != mask.shape:
        lu = lu[
            :: lu.shape[0] // mask.shape[0], :: lu.shape[1] // mask.shape[1]
        ]
    return np.where(hit & (lu == WEINGARTEN_SOURCE), WEINGARTEN, mask).astype(
        mask.dtype
    )


def read_mask(sample, stride=1, hand=True):
    """Reads the training mask of a sample with all derived labels.

    Args:
        sample: Sample folder.
        stride: Take every stride-th pixel.
        hand: Apply the hand labels.

    Returns:
        uint8 label mask.
    """
    with Image.open(pathlib.Path(sample) / "mask.png") as im:
        m = np.asarray(im)
    m = orchards.apply_to_mask(sample, label_rules(sample, m))
    if hand:
        m = manual_labels.apply_to_mask(sample, m)
    return m[::stride, ::stride] if stride > 1 else m


def ordered(channels):
    """Sorts channel names into CHANNELS order.

    Args:
        channels: Channel names.

    Returns:
        List in CHANNELS order.

    Raises:
        ValueError: An unknown channel name was given.
    """
    unknown = set(channels) - set(CHANNELS)
    if unknown:
        raise ValueError(
            f"unknown channels {sorted(unknown)}, available: {CHANNELS}"
        )
    return [c for c in CHANNELS if c in channels]


# ---------------------------------------------------------------- samples and
# splits


def split_samples(dataset_dir, tiles_csv=paths.TILES_CSV, channels=None):
    """Assigns the complete samples to train/val/test by their tile.

    Args:
        dataset_dir: Dataset folder.
        tiles_csv: Tile selection with the split column (select_tiles.py).
        channels: Only samples that have the files of these channels.

    Returns:
        Dict split -> list of sample folders.
    """
    split_of = {
        (r.e, r.n): r.split for r in pd.read_csv(tiles_csv).itertuples()
    }
    files = sorted({SOURCE[c][0] for c in channels}) if channels else []
    out = {"train": [], "val": [], "test": []}
    for d in sorted(pathlib.Path(dataset_dir).iterdir()):
        if (
            (d / "channels.json").exists()
            and (d / "mask.png").exists()
            and grid.tile_of(d) in split_of
            and all((d / f).exists() for f in files)
        ):
            out[split_of[grid.tile_of(d)]].append(d)
    return out


def load_sample(sample, channels=CHANNELS):
    """Decodes the requested channels and the mask of a sample.

    Args:
        sample: Sample folder.
        channels: Channel names.

    Returns:
        Tuple (uint8 inputs (C, H, W), mask (H, W)).
    """
    files = {}
    out = []
    for c in ordered(channels):
        name, band = SOURCE[c]
        if name not in files:
            with Image.open(pathlib.Path(sample) / name) as im:
                files[name] = np.asarray(im)
        out.append(files[name] if band is None else files[name][:, :, band])
    return np.stack(out), read_mask(sample)


def crop_window(x, mask, left, top):
    """Cuts a CROP window and reduces it to SIZE.

    Args:
        x: uint8 inputs (C, H, W).
        mask: Label mask (H, W).
        left: Window column.
        top: Window row.

    Returns:
        Tuple (uint8 inputs 2 x 2 averaged, mask taking every second pixel).
    """
    f = CROP // SIZE
    w = x[:, top : top + CROP, left : left + CROP].reshape(
        len(x), SIZE, f, SIZE, f
    )
    w = w.sum(axis=(2, 4), dtype=np.uint16)
    w = ((w + f * f // 2) // (f * f)).astype(np.uint8)
    return w, mask[top : top + CROP : f, left : left + CROP : f].copy()


# ---------------------------------------------------------------- class index
# and statistics


def _cell_counts(sample):
    """Counts label pixels of a sample on the CELL grid.

    Args:
        sample: Sample folder.

    Returns:
        uint16 array (NUM_CLASSES, rows, cols).
    """
    m = read_mask(sample)
    h, w = m.shape[0] // CELL, m.shape[1] // CELL
    m = (
        m[: h * CELL, : w * CELL]
        .reshape(h, CELL, w, CELL)
        .transpose(0, 2, 1, 3)
        .reshape(h, w, -1)
    )
    counts = np.zeros((NUM_CLASSES, h, w), np.uint16)
    for c in np.unique(m):
        counts[c] = (m == c).sum(axis=2)
    return counts


def class_index(samples, cache, workers=8):
    """Counts label pixels per sample on a 25 m grid, cached.

    Args:
        samples: Sample folders.
        cache: npz cache file, invalid when samples or labels change.
        workers: Processes.

    Returns:
        uint16 array (n_samples, NUM_CLASSES, 40, 40).
    """
    cache = pathlib.Path(cache)
    names = [pathlib.Path(s).name for s in samples]
    labels = np.array(
        [str(label_id) for label_id in annotations.LABELS]
    )  # the cache is only valid for the same label scheme
    manual = (
        manual_labels.signature(samples) + orchards.signature() + RULES_VERSION
    )  # ... and the same derived labels
    if cache.exists():
        z = np.load(cache)
        if (
            list(z["names"]) == names
            and "labels" in z
            and np.array_equal(z["labels"], labels)
            and (str(z["manual"]) if "manual" in z.files else EMPTY_SIGNATURE)
            == manual
        ):
            return z["counts"]
    with concurrent.futures.ProcessPoolExecutor(workers) as ex:
        counts = np.stack(list(ex.map(_cell_counts, samples, chunksize=8)))
    np.savez_compressed(
        cache,
        names=np.array(names),
        labels=labels,
        counts=counts,
        manual=manual,
    )
    return counts


def _channel_sums(args):
    """Sums the channel values of a sample (every 4th pixel).

    Args:
        args: Tuple (sample folder, channel names).

    Returns:
        Tuple (sums, sums of squares, number of pixels).
    """
    sample, channels = args
    x, _ = load_sample(sample, channels)
    x = (
        x[:, ::4, ::4].reshape(len(x), -1).astype(np.float64)
    )  # every 4th pixel is plenty
    return x.sum(1), (x**2).sum(1), x.shape[1]


def channel_stats(samples, cache, workers=8, channels=CHANNELS):
    """Computes channel mean and standard deviation, cached.

    Args:
        samples: Training sample folders.
        cache: JSON cache file; the channel names are appended.
        workers: Processes.
        channels: Channel names.

    Returns:
        Tuple (mean, std) as float32 arrays.
    """
    channels = ordered(channels)
    cache = pathlib.Path(cache)
    cache = cache.with_name(f"{cache.stem}_{'_'.join(channels)}{cache.suffix}")
    names = sorted(pathlib.Path(s).name for s in samples)
    if cache.exists():
        s = json.loads(cache.read_text())
        if s.get("names") == names and s.get("channels") == channels:
            return np.array(s["mean"], np.float32), np.array(
                s["std"], np.float32
            )
    with concurrent.futures.ProcessPoolExecutor(workers) as ex:
        parts = list(
            ex.map(_channel_sums, [(s, channels) for s in samples], chunksize=4)
        )
    n = sum(p[2] for p in parts)
    mean = sum(p[0] for p in parts) / n
    std = np.sqrt(sum(p[1] for p in parts) / n - mean**2)
    cache.write_text(
        json.dumps(
            {
                "channels": channels,
                "mean": mean.tolist(),
                "std": std.tolist(),
                "samples": len(samples),
                "names": names,
            },
            indent=2,
        )
    )
    return mean.astype(np.float32), std.astype(np.float32)


def target_class_probs(counts, balance_power):
    """Computes the class sampling targets.

    Args:
        counts: Output of class_index.
        balance_power: 1 = natural, 0.5 = square root, 0 = uniform.

    Returns:
        Tuple (target probabilities, natural pixel shares).
    """
    freq = counts.sum(axis=(0, 2, 3)).astype(np.float64)
    freq[IGNORE] = 0
    t = np.where(freq > 0, (freq / freq.sum()) ** balance_power, 0)
    return t / t.sum(), freq / freq.sum()


# ---------------------------------------------------------------- augmentation


def draw_augment(rng, cfg):
    """Draws the augmentation parameters of one crop.

    Args:
        rng: numpy Generator.
        cfg: Data settings (contrast, brightness, channel_jitter, channels,
            p_blank).

    Returns:
        float32 vector [rot90 k, mirror, contrast x n, brightness x n,
        blank x C], n = image channels, C = all channels.
    """
    n = sum(c in IMAGE for c in cfg["channels"])
    contrast = rng.uniform(
        1 - cfg["contrast"], 1 + cfg["contrast"]
    ) * rng.uniform(1 - cfg["channel_jitter"], 1 + cfg["channel_jitter"], n)
    brightness = (
        rng.uniform(-cfg["brightness"], cfg["brightness"])
        + rng.uniform(-cfg["channel_jitter"], cfg["channel_jitter"], n)
    ) * 255
    blank = rng.random(len(cfg["p_blank"])) < np.asarray(cfg["p_blank"])
    return np.concatenate(
        [[rng.integers(4), rng.random() < 0.5], contrast, brightness, blank]
    ).astype(np.float32)


def gpu_prepare(x, y, params, mean, std):
    """Reduces, augments and normalises a training batch on the GPU.

    Args:
        x: uint8 inputs (B, C, CROP, CROP).
        y: Labels (B, SIZE, SIZE).
        params: Augmentation parameters (draw_augment).
        mean: Channel means.
        std: Channel standard deviations.

    Returns:
        Tuple (normalised float inputs (B, C, SIZE, SIZE), long labels).
    """
    x = F.avg_pool2d(x.float(), CROP // SIZE)
    y = y.long()
    k, flip = params[:, 0].long(), params[:, 1].bool()
    for r in range(1, 4):  # rotate/mirror the crops of each kind together
        idx = (k == r).nonzero().flatten()
        if len(idx):
            x[idx], y[idx] = (
                torch.rot90(x[idx], r, (2, 3)),
                torch.rot90(y[idx], r, (1, 2)),
            )
    idx = flip.nonzero().flatten()
    if len(idx):
        x[idx], y[idx] = x[idx].flip(3), y[idx].flip(2)
    c = x.shape[1]
    n = (params.shape[1] - 2 - c) // 2  # image channels, the first n channels
    if n:
        img = x[:, :n]
        mu = img.mean((2, 3), keepdim=True)
        x[:, :n] = (
            (img - mu) * params[:, 2 : 2 + n, None, None]
            + mu
            + params[:, 2 + n : 2 + 2 * n, None, None]
        ).clamp(0, 255)
    return normalize_and_blank(x, mean, std, params[:, 2 + 2 * n :].bool()), y


def normalize_and_blank(x, mean, std, blank=None):
    """Normalises a batch and blanks single channels.

    Args:
        x: Batch (B, C, H, W).
        mean: Channel means.
        std: Channel standard deviations.
        blank: Optional bool (B, C); blanked channels become 0 (= mean).

    Returns:
        Normalised float batch.
    """
    x = (x.float() - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)
    if blank is not None:
        x = x * ~blank[:, :, None, None]
    return x


# ---------------------------------------------------------------- training
# stream


class BalancedCropStream(torch.utils.data.IterableDataset):
    """Endless stream of augmented, class-balanced training crops."""

    def __init__(self, samples, counts, cfg, seed=0):
        """Initialises the stream.

        Args:
            samples: Training sample folders.
            counts: Output of class_index for these samples.
            cfg: Data settings (see train.py).
            seed: Random seed.
        """
        self.samples, self.counts, self.cfg = samples, counts, cfg
        self.seed = seed
        self.target, _ = target_class_probs(counts, cfg["balance_power"])
        self.class_totals = counts.sum(axis=(2, 3)).astype(
            np.float64
        )  # (n_samples, classes)

    def _pick_sample(self, rng):
        """Draws a sample: a class by target, then a sample by its pixels.

        Args:
            rng: numpy Generator.

        Returns:
            Sample index.
        """
        c = rng.choice(NUM_CLASSES, p=self.target)
        w = self.class_totals[:, c]
        return int(rng.choice(len(w), p=w / w.sum()))

    def _pick_window(self, i, shape, rng):
        """Draws a crop position near a cell of a target class.

        Args:
            i: Sample index.
            shape: (height, width) of the sample.
            rng: numpy Generator.

        Returns:
            Tuple (left, top).
        """
        h, w = shape
        if rng.random() < self.cfg["random_crop_frac"]:
            return int(rng.integers(w - CROP + 1)), int(
                rng.integers(h - CROP + 1)
            )
        present = self.class_totals[i] > 0
        present[IGNORE] = False
        t = np.where(present, self.target, 0)
        c = rng.choice(NUM_CLASSES, p=t / t.sum())
        cells = self.counts[i, c].astype(np.float64).ravel()
        cell = rng.choice(len(cells), p=cells / cells.sum())
        cy, cx = divmod(cell, self.counts.shape[3])
        # a window containing the cell centre, at a random position around it
        px, py = cx * CELL + CELL // 2, cy * CELL + CELL // 2
        left = int(np.clip(px - rng.integers(CROP), 0, w - CROP))
        top = int(np.clip(py - rng.integers(CROP), 0, h - CROP))
        return left, top

    def __iter__(self):
        """Yields crops from a pool of decoded samples.

        Yields:
            Tuple (uint8 inputs (C, CROP, CROP), mask (SIZE, SIZE), augmentation
            parameters).
        """
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        rng = np.random.default_rng(
            [self.seed, wid, torch.initial_seed() % 2**32]
        )
        pool = []  # [sample index, x, mask, crops left]
        while True:
            while len(pool) < self.cfg["pool_size"]:
                i = self._pick_sample(rng)
                x, m = load_sample(self.samples[i], self.cfg["channels"])
                pool.append([i, x, m, self.cfg["crops_per_sample"]])
            k = int(rng.integers(len(pool)))
            slot = pool[k]
            i, x, m = slot[0], slot[1], slot[2]
            left, top = self._pick_window(i, m.shape, rng)
            # full-resolution window; reduction and augmentation run on the GPU
            # (gpu_prepare)
            xc = np.ascontiguousarray(
                x[:, top : top + CROP, left : left + CROP]
            )
            f = CROP // SIZE
            mc = np.ascontiguousarray(
                m[top : top + CROP : f, left : left + CROP : f]
            )
            params = draw_augment(rng, self.cfg)
            slot[3] -= 1
            if slot[3] <= 0:
                del pool[k]
            yield (
                torch.from_numpy(xc),
                torch.from_numpy(mc),
                torch.from_numpy(params),
            )


# ---------------------------------------------------------------- fixed
# validation set


def _val_crops(args):
    """Cuts deterministic uniform crops of one sample.

    Args:
        args: Tuple (sample, crops, seed, channel names).

    Returns:
        Tuple (uint8 inputs (n, C, SIZE, SIZE), masks (n, SIZE, SIZE)).
    """
    sample, n, seed, channels = args
    rng = np.random.default_rng(seed)
    x, m = load_sample(sample, channels)
    xs = np.empty((n, len(x), SIZE, SIZE), np.uint8)
    ms = np.empty((n, SIZE, SIZE), m.dtype)
    for j in range(n):
        left, top = (
            int(rng.integers(m.shape[1] - CROP + 1)),
            int(rng.integers(m.shape[0] - CROP + 1)),
        )
        xs[j], ms[j] = crop_window(x, m, left, top)
    return xs, ms


def fixed_crops(samples, per_sample, seed, workers=8, channels=CHANNELS):
    """Cuts a deterministic validation set.

    The windows depend only on seed and samples. The result is written into
    preallocated arrays to halve the peak memory.

    Args:
        samples: Sample folders.
        per_sample: Crops per sample.
        seed: Random seed.
        workers: Processes.
        channels: Channel names.

    Returns:
        Tuple (uint8 inputs (N, C, SIZE, SIZE), masks (N, SIZE, SIZE)).
    """
    jobs = [
        (s, per_sample, seed * 100003 + k, channels)
        for k, s in enumerate(samples)
    ]
    x = np.empty(
        (len(samples) * per_sample, len(ordered(channels)), SIZE, SIZE),
        np.uint8,
    )
    y = None
    with concurrent.futures.ProcessPoolExecutor(workers) as ex:
        for k, (xs, ms) in enumerate(ex.map(_val_crops, jobs)):
            if y is None:
                y = np.empty((len(x), SIZE, SIZE), ms.dtype)
            (
                x[k * per_sample : (k + 1) * per_sample],
                y[k * per_sample : (k + 1) * per_sample],
            ) = xs, ms
    return x, y


def coverage(samples):
    """Returns the number of crops covering the area of the samples once.

    Args:
        samples: Sample folders.
    """
    return math.ceil(len(samples) * (5000 / CROP) ** 2)
