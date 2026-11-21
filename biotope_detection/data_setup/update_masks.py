"""Rebuilds the land use and training masks of existing samples.

Needed after changing the class table or border zones in annotations.py. The
sample position comes from its world file, so no raw data is needed.

Usage:
    python -m biotope_detection.data_setup.update_masks [--combine-only]
"""

import argparse
import concurrent.futures
import functools
import pathlib

import numpy as np
from PIL import Image
from rasterio.features import rasterize

from biotope_detection import annotations
from biotope_detection import grid
from biotope_detection import paths
from biotope_detection.data_setup import download_tiles


def update(sample, landuse_dir, pal, label_pal, combine_only=False):
    """Rewrites mask_landuse.png and mask.png of one sample.

    Args:
        sample: Sample folder.
        landuse_dir: Folder with the land use GeoPackages.
        pal: Palette of the source id masks.
        label_pal: Palette of the training mask.
        combine_only: Only rebuild mask.png from the existing source masks.

    Returns:
        Share of background (label 0) pixels in the new mask.
    """
    # label scheme changed only: rebuild mask.png from the existing source masks
    if combine_only:
        mask = np.array(Image.open(sample / "mask_landuse.png"))
        combined = annotations.combine_masks(
            mask, np.array(Image.open(sample / "mask_biotope.png"))
        )
        download_tiles.write_png(
            combined, sample / "mask.png", sample / "rgb.pgw", label_pal
        )
        return (combined == 0).mean()
    transform = grid.sample_transform(sample / "rgb.pgw")
    with Image.open(sample / "rgb.png") as im:
        width, height = im.size
    bounds = (
        transform.c,
        transform.f + transform.e * height,
        transform.c + transform.a * width,
        transform.f,
    )
    shapes = annotations.landuse_shapes(landuse_dir, bounds)
    mask = (
        rasterize(
            shapes,
            out_shape=(height, width),
            transform=transform,
            fill=0,
            dtype="uint8",
        )
        if shapes
        else np.zeros((height, width), dtype="uint8")
    )
    download_tiles.write_png(
        mask, sample / "mask_landuse.png", sample / "rgb.pgw", pal
    )
    combined = annotations.combine_masks(
        mask, np.array(Image.open(sample / "mask_biotope.png"))
    )
    download_tiles.write_png(
        combined, sample / "mask.png", sample / "rgb.pgw", label_pal
    )
    return (combined == 0).mean()


def main():
    """Updates the masks of the given or all samples in parallel."""
    p = argparse.ArgumentParser()
    p.add_argument(
        "samples", nargs="*", help="sample folders (default: all in --dataset)"
    )
    p.add_argument("--dataset", default=str(paths.DATASET_DIR))
    p.add_argument("--landuse", default=str(paths.LANDUSE_DIR))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument(
        "--combine-only",
        action="store_true",
        help="only rebuild mask.png (after changing LABELS)",
    )
    args = p.parse_args()
    samples = [pathlib.Path(s) for s in args.samples] or sorted(
        d
        for d in pathlib.Path(args.dataset).iterdir()
        if (d / "rgb.pgw").exists()
    )
    annotations.write_class_table(pathlib.Path(args.dataset) / "classes.csv")
    pal, label_pal = (
        annotations.palette(),
        annotations.palette(annotations.LABELS),
    )
    for folder in (
        pathlib.Path(args.landuse),
        paths.SMALL_WATER_DIR,
    ):  # extent caches, once
        if folder.exists():
            annotations.gpkgs_in(folder, (0, 0, 0, 0))
    work = functools.partial(
        update,
        landuse_dir=pathlib.Path(args.landuse),
        pal=pal,
        label_pal=label_pal,
        combine_only=args.combine_only,
    )
    with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
        for k, (sample, share) in enumerate(
            zip(samples, ex.map(work, samples, chunksize=4)), 1
        ):
            if k % 100 == 0 or k == len(samples):
                print(
                    f"[{k}/{len(samples)}] {sample.name}: background "
                    f"{share:.1%}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
