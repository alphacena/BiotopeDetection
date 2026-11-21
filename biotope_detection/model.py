"""Segmentation model: U-Net construction and checkpoint loading.

Shared by training, evaluation, prediction and the viewer, so every part
builds the model and reads the input channels of a checkpoint the same way.
"""

import argparse

import segmentation_models_pytorch as smp
import torch

from biotope_detection.training import dataset


def build_model(args):
    """Builds the U-Net for the channels and encoder of a run.

    Args:
        args: Namespace with ``encoder``, ``weights`` ("none" for random) and
            ``channels``.

    Returns:
        Untrained smp.Unet with one output per training label.
    """
    weights = None if args.weights == "none" else args.weights
    if weights and args.encoder.startswith("tu-"):
        weights = True  # timm encoders: True loads the ImageNet weights.
    return smp.Unet(
        args.encoder,
        encoder_weights=weights,
        in_channels=len(args.channels),
        classes=dataset.NUM_CLASSES,
    )


def configure_channels(args):
    """Normalises the channel settings of a run in place.

    Checkpoints from before channel selection used all 8 channels and no
    per-channel blanking.

    Args:
        args: Namespace with ``channels`` (comma-separated string or list)
            and ``blank`` (e.g. "twi=0.15,veg=0.15").

    Returns:
        The same namespace; ``channels`` as an ordered list and ``p_blank``
        with one blanking probability per channel.

    Raises:
        ValueError: ``blank`` names a channel that is not used.
    """
    if getattr(args, "channels", None) is None:
        args.channels, args.blank = list(dataset.CHANNELS), ""
    if isinstance(args.channels, str):
        names = [c.strip() for c in args.channels.split(",") if c.strip()]
        args.channels = dataset.ordered(names)
    blank = {}
    if getattr(args, "blank", ""):
        pairs = args.blank.replace(" ", "").split(",")
        blank = dict(kv.split("=") for kv in pairs if kv)
    unknown = set(blank) - set(args.channels)
    if unknown:
        raise ValueError(
            f"blank names channels not in channels: {sorted(unknown)}"
        )
    args.p_blank = [float(blank.get(c, 0)) for c in args.channels]
    return args


def load_model(path, device):
    """Loads a trained model and its normalisation for inference.

    Args:
        path: Checkpoint file (best.pt, last.pt, ...).
        device: Torch device the model and statistics are moved to.

    Returns:
        Tuple (model in eval mode, channel mean, channel std, run args,
        checkpoint dict).
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    run_args = configure_channels(argparse.Namespace(**ckpt["args"]))
    run_args.weights = "none"
    model = build_model(run_args)
    model.load_state_dict(ckpt["model"])
    model = model.to(device).to(memory_format=torch.channels_last).eval()
    mean = torch.tensor(
        ckpt["channel_mean"], dtype=torch.float32, device=device
    )
    std = torch.tensor(ckpt["channel_std"], dtype=torch.float32, device=device)
    return model, mean, std, run_args, ckpt
