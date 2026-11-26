r"""Trains the U-Net for biotope and land use segmentation.

Class-balanced random crops (dataset.py) feed a U-Net with an
ImageNet-pretrained encoder (default ResNet34). Loss: cross-entropy + Dice
(losses.py). After every epoch the model is validated on fixed crops of the
validation split (evaluation/metrics.py). Each run writes logs, CSV metrics,
confusion matrices, checkpoints and plots to runs/<timestamp>_<name>/.

Usage:
    python -m biotope_detection.training.train --name baseline
    python -m biotope_detection.training.train \
        --resume runs/<run>/checkpoints/last.pt
    python -m biotope_detection.training.train --name partial05 \
        --init runs/<run>/checkpoints/best.pt --partial-weight 0.5 \
        --epochs 5 --lr 3e-5 --warmup-epochs 0.2
"""

import argparse
import csv
import datetime
import json
import logging
import math
import pathlib
import platform
import queue
import sys
import threading
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch

from biotope_detection import annotations
from biotope_detection import model as model_lib
from biotope_detection import paths
from biotope_detection.evaluation import metrics
from biotope_detection.training import dataset
from biotope_detection.training import losses
from biotope_detection.training import plot_runs

log = logging.getLogger("train")


def parse_args():
    """Parses the command line.

    Returns:
        argparse.Namespace with normalised channel settings.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", default="run")
    p.add_argument("--dataset", default=str(paths.DATASET_DIR))
    p.add_argument("--tiles", default=str(paths.TILES_CSV))
    p.add_argument("--runs", default=str(paths.RUNS_DIR))
    # Model.
    p.add_argument(
        "--encoder",
        default="resnet34",
        help="smp encoder, e.g. resnet34 or tu-convnext_tiny",
    )
    p.add_argument(
        "--weights", default="imagenet", help="'none' for random init"
    )
    # Schedule.
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument(
        "--epoch-crops",
        type=int,
        default=0,
        help="crops per epoch; 0 = cover the training area once",
    )
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument(
        "--dice-weight", type=float, default=1.0, help="loss = CE + w * Dice"
    )
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument(
        "--partial-weight",
        type=float,
        default=1.0,
        help="partial-label loss weight of hidden biotopes; 1 = normal loss",
    )
    p.add_argument(
        "--init",
        help="fine-tuning: start from the weights of this checkpoint",
    )
    # Data.
    p.add_argument("--workers", type=int, default=14, help="loader processes")
    p.add_argument(
        "--balance-power",
        type=float,
        default=0.5,
        help="1 natural, 0.5 square root, 0 uniform class frequency",
    )
    p.add_argument("--random-crop-frac", type=float, default=0.2)
    p.add_argument("--pool-size", type=int, default=2)
    p.add_argument("--crops-per-sample", type=int, default=64)
    p.add_argument("--contrast", type=float, default=0.2)
    p.add_argument("--brightness", type=float, default=0.1)
    p.add_argument("--channel-jitter", type=float, default=0.05)
    p.add_argument(
        "--channels",
        default="red,green,blue,twi,veg",
        help=f"input channels from {','.join(dataset.CHANNELS)}",
    )
    p.add_argument(
        "--blank",
        default="twi=0.15,veg=0.15",
        help="per-channel probability of blanking it in a crop",
    )
    p.add_argument("--val-per-sample", type=int, default=4)
    # Logging and checkpoints.
    p.add_argument("--log-every", type=int, default=20, help="steps")
    p.add_argument("--checkpoint-minutes", type=float, default=15)
    p.add_argument("--keep-every", type=int, default=10, help="epochs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", help="checkpoint to continue from")
    return model_lib.configure_channels(p.parse_args())


def setup_logging(run_dir):
    """Logs to run_dir/train.log and stdout.

    Args:
        run_dir: Run folder.
    """
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (
        logging.FileHandler(run_dir / "train.log"),
        logging.StreamHandler(sys.stdout),
    ):
        h.setFormatter(fmt)
        log.addHandler(h)


class CsvLog:
    """Appends rows to a CSV file, writing the header once."""

    def __init__(self, path, fields):
        """Creates the file with its header if it does not exist.

        Args:
            path: CSV file.
            fields: Column names.
        """
        self.path, self.fields = path, fields
        if not path.exists():
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(fields)

    def write(self, **row):
        """Appends one row; missing fields stay empty.

        Args:
            **row: Values by column name.
        """
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([row.get(k, "") for k in self.fields])


def lr_factor(step, warmup, total):
    """Learning rate factor: linear warm-up, then cosine decay to 0.

    Args:
        step: Current optimiser step.
        warmup: Warm-up steps.
        total: Total steps.

    Returns:
        Factor applied to the base learning rate.
    """
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1 + math.cos(math.pi * progress))


def fill_batches(items, batch_size, q):
    """Endlessly puts stacked, pinned batches into a queue.

    Args:
        items: Iterator of (x, y, augmentation params) crops.
        batch_size: Crops per batch.
        q: Target queue.
    """
    while True:
        xs, ys, ps = zip(*(next(items) for _ in range(batch_size)))
        q.put(
            (
                torch.stack(xs).pin_memory(),
                torch.stack(ys).pin_memory(),
                torch.stack(ps).pin_memory(),
            )
        )


def batched(items, batch_size, prefetch=3):
    """Assembles batches from single crops in a background thread.

    The thread stacks and pins the crops while the GPU computes the previous
    step, so one batch mixes crops of all loader workers.

    Args:
        items: Iterator of (x, y, augmentation params) crops.
        batch_size: Crops per batch.
        prefetch: Batches kept ready.

    Yields:
        Pinned tensors (x, y, params) of one batch.
    """
    q = queue.Queue(maxsize=prefetch)
    threading.Thread(
        target=fill_batches, args=(items, batch_size, q), daemon=True
    ).start()
    while True:
        yield q.get()


class Trainer:
    """Holds the state of one training run and writes its outputs."""

    def __init__(self, args, device):
        """Prepares data, model, optimiser and logs.

        Args:
            args: Parsed command line (parse_args).
            device: Torch device.
        """
        self.args, self.device = args, device
        self.ckpt = None
        if args.resume:
            self.ckpt = torch.load(
                args.resume, map_location="cpu", weights_only=False
            )
            keep = {"resume", "workers", "log_every", "checkpoint_minutes"}
            for k, v in self.ckpt["args"].items():
                if k not in keep:
                    setattr(args, k, v)
            self.run_dir = pathlib.Path(args.resume).parent.parent
        else:
            stamp = f"{datetime.datetime.now():%Y%m%d_%H%M%S}"
            self.run_dir = pathlib.Path(args.runs) / f"{stamp}_{args.name}"
        (self.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "confusion").mkdir(exist_ok=True)
        setup_logging(self.run_dir)
        log.info(
            "run folder %s%s",
            self.run_dir,
            f", resuming from {args.resume}" if self.ckpt else "",
        )
        self.run_start = time.time() - (
            self.ckpt.get("elapsed", 0) if self.ckpt else 0
        )
        self._setup_data()
        self._setup_model()
        self._setup_logs()

    def _setup_data(self):
        """Builds the splits, statistics, crop stream and validation set."""
        args = self.args
        self.splits = dataset.split_samples(
            args.dataset, args.tiles, args.channels
        )
        train = self.splits["train"]
        self.counts = dataset.class_index(
            train,
            pathlib.Path(args.dataset) / "class_index_train.npz",
            args.workers,
        )
        self.init = None
        if args.init and not self.ckpt:
            self.init = torch.load(
                args.init, map_location="cpu", weights_only=False
            )
        if self.init:  # Fine-tuning keeps the original normalisation.
            init_channels = self.init["args"].get("channels", dataset.CHANNELS)
            if dataset.ordered(init_channels) != args.channels:
                raise SystemExit(
                    f"--init model uses channels {init_channels}, "
                    f"not {args.channels}"
                )
            self.mean = np.array(self.init["channel_mean"], np.float32)
            self.std = np.array(self.init["channel_std"], np.float32)
        else:
            self.mean, self.std = dataset.channel_stats(
                train,
                pathlib.Path(args.dataset) / "channel_stats.json",
                args.workers,
                args.channels,
            )
        blanked = ", ".join(
            f"{c} {p:.0%}" for c, p in zip(args.channels, args.p_blank) if p
        )
        log.info(
            "channels %s; blanked at random: %s",
            ", ".join(args.channels),
            blanked or "none",
        )
        self.target, self.natural = dataset.target_class_probs(
            self.counts, args.balance_power
        )
        if not args.epoch_crops:
            args.epoch_crops = dataset.coverage(train)
        log.info(
            "samples train/val/test %d/%d/%d; one epoch = %d crops",
            len(train),
            len(self.splits["val"]),
            len(self.splits["test"]),
            args.epoch_crops,
        )
        cfg_keys = (
            "balance_power",
            "random_crop_frac",
            "pool_size",
            "crops_per_sample",
            "contrast",
            "brightness",
            "channel_jitter",
            "channels",
            "p_blank",
        )
        stream = dataset.BalancedCropStream(
            train,
            self.counts,
            {k: getattr(args, k) for k in cfg_keys},
            seed=args.seed + (self.ckpt["step"] if self.ckpt else 0),
        )
        loader = torch.utils.data.DataLoader(
            stream,
            batch_size=None,
            num_workers=args.workers,
            persistent_workers=True,
            prefetch_factor=6,
        )
        # Fork the loader workers now, while this process is still small:
        # pages written after the fork (e.g. the validation set) would be
        # copied into every worker and can exhaust the memory.
        self.crops = iter(loader)
        t = time.time()
        self.val_x, self.val_y = dataset.fixed_crops(
            self.splits["val"],
            args.val_per_sample,
            seed=1,
            workers=args.workers,
            channels=args.channels,
        )
        log.info(
            "validation set: %d fixed crops (%.0f s)",
            len(self.val_x),
            time.time() - t,
        )
        self.mean_t = torch.from_numpy(self.mean).to(self.device)
        self.std_t = torch.from_numpy(self.std).to(self.device)

    def _setup_model(self):
        """Builds model, optimiser, schedule and loss; restores a checkpoint."""
        args = self.args
        self.model = model_lib.build_model(args).to(self.device)
        self.model = self.model.to(memory_format=torch.channels_last)
        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        self.steps_per_epoch = args.epoch_crops // args.batch_size
        self.total_steps = self.steps_per_epoch * args.epochs
        warmup = int(args.warmup_epochs * self.steps_per_epoch)
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: lr_factor(s, warmup, self.total_steps)
        )
        self.start_epoch, self.step, self.best = 0, 0, -1.0
        self.loss_fn = losses.SegLoss(
            args.dice_weight, args.partial_weight, self.device
        )
        log.info(
            "loss: cross-entropy + %s x Dice%s",
            args.dice_weight,
            f", partial labels (weight {args.partial_weight})"
            if args.partial_weight < 1
            else "",
        )
        if self.init:
            self.model.load_state_dict(self.init["model"])
            log.info(
                "fine-tuning from %s (epoch %s)", args.init, self.init["epoch"]
            )
        if self.ckpt:
            self.model.load_state_dict(self.ckpt["model"])
            self.opt.load_state_dict(self.ckpt["optimizer"])
            self.sched.load_state_dict(self.ckpt["scheduler"])
            # "epoch" counts completed epochs at an epoch end, the running
            # epoch for a mid-epoch checkpoint.
            self.start_epoch = self.ckpt["epoch"]
            self.step = self.ckpt["step"]
            self.best = self.ckpt["best_miou"]
        else:
            self._write_config()
        n_params = sum(p.numel() for p in self.model.parameters())
        log.info(
            "model U-Net/%s (%s), %.1f M parameters; %d epochs x %d steps, "
            "batch %d",
            args.encoder,
            args.weights,
            n_params / 1e6,
            args.epochs,
            self.steps_per_epoch,
            args.batch_size,
        )

    def _write_config(self):
        """Writes config.json with all settings of a new run."""
        args, device = self.args, self.device
        gpu = torch.cuda.get_device_name() if device.type == "cuda" else "cpu"
        config = {
            "args": vars(args),
            "steps_per_epoch": self.steps_per_epoch,
            "total_steps": self.total_steps,
            "samples": {k: len(v) for k, v in self.splits.items()},
            "val_crops": len(self.val_x),
            "channels": args.channels,
            "channel_mean": self.mean.tolist(),
            "channel_std": self.std.tolist(),
            "labels": [(label, n) for label, n, *_ in annotations.LABELS],
            "class_share_natural": self.natural.round(5).tolist(),
            "class_share_target": self.target.round(5).tolist(),
            "params": sum(p.numel() for p in self.model.parameters()),
            "env": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "smp": smp.__version__,
                "gpu": gpu,
                "host": platform.node(),
            },
        }
        (self.run_dir / "config.json").write_text(json.dumps(config, indent=2))

    def _setup_logs(self):
        """Opens the step, epoch and class CSV logs."""
        blank_cols = [f"blank_{c}" for c in self.args.channels]
        self.step_log = CsvLog(
            self.run_dir / "steps.csv",
            [
                "step",
                "epoch",
                "time",
                "loss",
                "ce",
                "dice",
                "lr",
                "grad_norm",
                "crops_per_s",
                "data_wait",
                "gpu_mem_gb",
            ]
            + blank_cols,
        )
        self.epoch_log = CsvLog(
            self.run_dir / "epochs.csv",
            [
                "epoch",
                "step",
                "time",
                "epoch_minutes",
                "lr",
                "train_loss",
                "train_ce",
                "train_dice",
                "val_loss",
                "val_ce",
                "val_dice",
                "pixel_acc",
                "miou",
                "miou_biotope",
                "miou_landuse",
                "macro_f1",
                "best",
            ],
        )
        self.class_log = CsvLog(
            self.run_dir / "classes.csv",
            [
                "epoch",
                "label",
                "name",
                "iou",
                "precision",
                "recall",
                "f1",
                "val_pixels",
                "train_share",
                "target_share",
            ],
        )

    def save_checkpoint(self, name, epoch):
        """Writes a checkpoint atomically.

        Args:
            name: File name in run_dir/checkpoints.
            epoch: Epoch number stored in the checkpoint.
        """
        path = self.run_dir / "checkpoints" / name
        tmp = path.with_name(path.name + ".part")
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.opt.state_dict(),
                "scheduler": self.sched.state_dict(),
                "epoch": epoch,
                "step": self.step,
                "best_miou": self.best,
                "args": vars(self.args),
                "elapsed": time.time() - self.run_start,
                "channel_mean": self.mean.tolist(),
                "channel_std": self.std.tolist(),
                "channels": dataset.CHANNELS,
                "labels": [(label, n) for label, n, *_ in annotations.LABELS],
            },
            tmp,
        )
        tmp.replace(path)

    def plot(self):
        """Redraws the run's plots; a plotting error never stops training."""
        try:
            r = plot_runs.load_run(self.run_dir)
            out = self.run_dir / "plots"
            out.mkdir(exist_ok=True)
            plot_runs.plot_curves([r], out)
            plot_runs.plot_classes(r, out)
            plot_runs.plot_confusion(r, out)
        except Exception as err:  # noqa: BLE001
            log.warning("plotting failed: %r", err)

    def train(self):
        """Runs all remaining epochs."""
        args = self.args
        self.model.train()
        batches = batched(self.crops, args.batch_size)
        self.t_ckpt = time.time()
        for epoch in range(self.start_epoch, args.epochs):
            steps = self.steps_per_epoch
            if epoch == self.start_epoch:
                steps -= self.step % self.steps_per_epoch
            t_epoch = time.time()
            train_loss = self._train_epoch(epoch, steps, batches)
            if train_loss is None:
                return
            self._validate(epoch, t_epoch, train_loss)
            self.plot()
        self.plot()
        log.info(
            "finished: best val mIoU %.4f, %.2f h; plots in %s",
            self.best,
            (time.time() - self.run_start) / 3600,
            self.run_dir / "plots",
        )

    def _train_epoch(self, epoch, steps, batches):
        """Trains for a number of steps.

        Args:
            epoch: Zero-based epoch index.
            steps: Optimiser steps to run.
            batches: Batch iterator (batched).

        Returns:
            Mean (loss, ce, dice) over the epoch, or None if the loss
            became non-finite.
        """
        args, device = self.args, self.device
        n_ch = len(args.channels)
        sums, n_sum = np.zeros(3), 0
        self.label_pixels = np.zeros(dataset.NUM_CLASSES)
        window = self._new_window(n_ch)
        for _ in range(steps):
            t0 = time.time()
            x, y, params = next(batches)
            window["wait"] += time.time() - t0
            blank = params[:, -n_ch:]
            x, y = dataset.gpu_prepare(
                x.to(device, non_blocking=True),
                y.to(device, non_blocking=True),
                params.to(device, non_blocking=True),
                self.mean_t,
                self.std_t,
            )
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.model(x)
            loss, ce, dice = self.loss_fn(logits, y)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), args.grad_clip
            )
            self.opt.step()
            self.sched.step()
            self.step += 1

            values = (loss.item(), ce.item(), dice.item())
            if not math.isfinite(values[0]):
                log.error("step %d: loss %s, stopping", self.step, values[0])
                self.save_checkpoint("nan.pt", epoch)
                return None
            sums += values
            n_sum += 1
            self.label_pixels += np.bincount(
                y.flatten().cpu().numpy(), minlength=dataset.NUM_CLASSES
            )
            for k, v in zip(("loss", "ce", "dice", "grad"), (*values, grad)):
                window[k] += float(v)
            window["n"] += 1
            window["crops"] += len(x)
            window["blank"] += blank.float().sum(0).numpy()
            if self.step % args.log_every == 0:
                self._log_step(epoch, window)
                window = self._new_window(n_ch)
            if time.time() - self.t_ckpt > args.checkpoint_minutes * 60:
                self.save_checkpoint("last.pt", epoch)
                self.t_ckpt = time.time()
                log.info("checkpoint last.pt (step %d)", self.step)
        return sums / max(1, n_sum)

    @staticmethod
    def _new_window(n_channels):
        """Returns empty running sums for the step log.

        Args:
            n_channels: Number of input channels.
        """
        return {
            "loss": 0.0,
            "ce": 0.0,
            "dice": 0.0,
            "grad": 0.0,
            "wait": 0.0,
            "n": 0,
            "crops": 0,
            "blank": np.zeros(n_channels),
            "t": time.time(),
        }

    def _log_step(self, epoch, window):
        """Writes one row of steps.csv and a log line.

        Args:
            epoch: Zero-based epoch index.
            window: Running sums since the last log row.
        """
        dt = time.time() - window["t"]
        n = window["n"]
        gpu_mem = 0
        if self.device.type == "cuda":
            gpu_mem = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        row = {
            "step": self.step,
            "epoch": epoch + 1,
            "time": round(time.time() - self.run_start, 1),
            "loss": round(window["loss"] / n, 5),
            "ce": round(window["ce"] / n, 5),
            "dice": round(window["dice"] / n, 5),
            "lr": f"{self.sched.get_last_lr()[0]:.3e}",
            "grad_norm": round(window["grad"] / n, 4),
            "crops_per_s": round(window["crops"] / dt, 1),
            "data_wait": round(window["wait"] / dt, 3),
            "gpu_mem_gb": gpu_mem,
        }
        for k, c in enumerate(self.args.channels):
            row[f"blank_{c}"] = round(window["blank"][k] / window["crops"], 3)
        self.step_log.write(**row)
        log.info(
            "epoch %d step %d/%d loss %.4f (ce %.4f, dice %.4f) lr %s | "
            "%s crops/s, data wait %.0f%%",
            epoch + 1,
            self.step,
            self.total_steps,
            row["loss"],
            row["ce"],
            row["dice"],
            row["lr"],
            row["crops_per_s"],
            row["data_wait"] * 100,
        )

    def _validate(self, epoch, t_epoch, train):
        """Validates, logs the epoch and writes checkpoints.

        Args:
            epoch: Zero-based epoch index.
            t_epoch: Start time of the epoch.
            train: Mean (loss, ce, dice) of the training steps.
        """
        args = self.args
        t_val = time.time()
        val_ce, val_dice, conf = metrics.evaluate(
            self.model,
            self.val_x,
            self.val_y,
            self.mean_t,
            self.std_t,
            self.device,
            args.batch_size,
            self.loss_fn,
        )
        m = metrics.metrics_from_confusion(conf)
        np.save(self.run_dir / "confusion" / f"epoch_{epoch + 1:03d}.npy", conf)
        is_best = m["miou"] > self.best
        self.best = max(self.best, m["miou"])
        val_loss = val_ce + args.dice_weight * val_dice
        self.epoch_log.write(
            epoch=epoch + 1,
            step=self.step,
            time=round(time.time() - self.run_start, 1),
            epoch_minutes=round((time.time() - t_epoch) / 60, 2),
            lr=f"{self.sched.get_last_lr()[0]:.3e}",
            train_loss=round(train[0], 5),
            train_ce=round(train[1], 5),
            train_dice=round(train[2], 5),
            val_loss=round(val_loss, 5),
            val_ce=round(val_ce, 5),
            val_dice=round(val_dice, 5),
            **{
                k: round(m[k], 5)
                for k in (
                    "pixel_acc",
                    "miou",
                    "miou_biotope",
                    "miou_landuse",
                    "macro_f1",
                )
            },
            best=int(is_best),
        )
        share = self.label_pixels / max(1, self.label_pixels[1:].sum())
        per_class = m["per_class"]
        for label, name, *_ in annotations.LABELS[1:]:
            self.class_log.write(
                epoch=epoch + 1,
                label=label,
                name=name,
                **{
                    k: round(float(per_class[k][label]), 5)
                    if np.isfinite(per_class[k][label])
                    else ""
                    for k in ("iou", "precision", "recall", "f1")
                },
                val_pixels=int(per_class["support"][label]),
                train_share=round(float(share[label]), 6),
                target_share=round(float(self.target[label]), 6),
            )
        log.info(
            "=== epoch %d/%d: train loss %.4f | val loss %.4f, pixel acc "
            "%.3f, mIoU %.3f (biotope %.3f, land use %.3f), macro F1 %.3f%s "
            "| epoch %.1f min (val %.0f s)",
            epoch + 1,
            args.epochs,
            train[0],
            val_loss,
            m["pixel_acc"],
            m["miou"],
            m["miou_biotope"],
            m["miou_landuse"],
            m["macro_f1"],
            " NEW BEST" if is_best else "",
            (time.time() - t_epoch) / 60,
            time.time() - t_val,
        )
        self.save_checkpoint("last.pt", epoch + 1)
        self.t_ckpt = time.time()
        if is_best:
            self.save_checkpoint("best.pt", epoch + 1)
        if (epoch + 1) % args.keep_every == 0:
            self.save_checkpoint(f"epoch_{epoch + 1:03d}.pt", epoch + 1)


def main():
    """Parses the arguments and trains."""
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    Trainer(args, device).train()


if __name__ == "__main__":
    main()
