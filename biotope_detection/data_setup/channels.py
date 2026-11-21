"""Adds the terrain channels to dataset samples.

Every sample gets dem.png (terrain height), hand.png (height above nearest
drainage), twi.png (topographic wetness index) and veg.png (vegetation height
= DOM1 surface - DGM1 terrain) at 0.2 m, resampled from the 1 m statewide
tiles. Values are scaled to 8 bit; the ranges are stored in channels.json
(value = min + pixel / 255 * (max - min)). channels.json is written last and
marks a sample as complete.

Usage:
    python -m biotope_detection.data_setup.channels [samples ...]
"""

import argparse
import collections
import concurrent.futures
import io
import json
import pathlib
import shutil
import time
import urllib.request
import zipfile

import numpy as np
import rasterio
from PIL import Image
from rasterio.fill import fillnodata
from rasterio.io import MemoryFile
from rasterio.warp import Resampling
from rasterio.warp import reproject

from biotope_detection import grid
from biotope_detection import paths

DOM1_URL = "https://opengeodata.lgl-bw.de/data/dom1"
HAND_MAX = 50.0  # m
TWI_MIN, TWI_MAX = 0.0, 20.0
VEG_MAX = 40.0  # m
EDGE_FILL_PX = 3  # 0.6 m
TERRAIN = ["dem", "hand", "twi", "veg"]


def resample(src, transform, shape):
    """Resamples band 1 of a raster bilinearly into a sample grid.

    Args:
        src: Open rasterio dataset.
        transform: Affine transform of the sample.
        shape: (height, width) of the sample.

    Returns:
        float32 array, NaN where no data.
    """
    out = np.full(shape, np.nan, dtype="float32")
    reproject(
        rasterio.band(src, 1),
        out,
        dst_transform=transform,
        dst_crs="EPSG:25832",
        src_nodata=src.nodata,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    return out


def fill_seam(arr, pixels=EDGE_FILL_PX):
    """Fills no-data cells within a few pixels of valid data.

    Some DOP20 images are shifted by up to 0.15 m against the 1 km grid, so
    their outermost pixels lie just outside the height tile. Larger gaps stay
    no data.

    Args:
        arr: float32 array with NaN as no data.
        pixels: Maximum fill distance in pixels.

    Returns:
        Filled array.
    """
    nan = np.isnan(arr)
    if nan.any() and not nan.all():
        arr = fillnodata(
            arr, mask=~nan, max_search_distance=pixels, smoothing_iterations=0
        )
    return arr


def fetch_dom1(e, n, retries=4):
    """Downloads the DOM1 surface model of a 2 km tile into memory.

    Args:
        e: Tile easting in km.
        n: Tile northing in km.
        retries: Retries with exponential backoff.

    Returns:
        List of GeoTIFF file contents (bytes).
    """
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(
                f"{DOM1_URL}/dom1_32_{e}_{n}_2_bw.zip", timeout=300
            ) as r:
                data = r.read()
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                return [z.read(m) for m in z.namelist() if m.endswith(".tif")]
        except Exception as err:  # timeouts, resets, truncated zips
            if attempt == retries:
                raise
            print(
                f"  DOM1 {e}_{n}: {type(err).__name__}: {err}, retry in "
                f"{10 * 2**attempt} s",
                flush=True,
            )
            time.sleep(10 * 2**attempt)


def to_png(arr, lo, hi, path, pgw):
    """Scales an array to 8 bit and writes it as georeferenced PNG.

    Args:
        arr: float32 array; NaN becomes 0.
        lo: Value mapped to 0.
        hi: Value mapped to 255.
        path: Target PNG.
        pgw: World file copied next to the PNG.
    """
    scaled = np.clip((arr - lo) / (hi - lo), 0, 1) * 255
    tmp = path.with_name(
        path.name + ".part"
    )  # an interrupted run leaves no truncated png
    Image.fromarray(
        np.nan_to_num(scaled, nan=0).round().astype("uint8"), mode="L"
    ).save(tmp, format="PNG")
    tmp.rename(path)
    shutil.copy(pgw, path.with_suffix(".pgw"))


def dom1_from_zip(path):
    """Reads the DOM1 GeoTIFFs from a downloaded zip.

    Args:
        path: DOM1 zip file.

    Returns:
        List of GeoTIFF file contents (bytes).
    """
    with zipfile.ZipFile(path) as z:
        return [z.read(m) for m in z.namelist() if m.endswith(".tif")]


def add_channels(sample, data, dom_tifs, out=None, channels=TERRAIN):
    """Writes the requested terrain channels and channels.json of a sample.

    Args:
        sample: Sample folder (with rgb.png and rgb.pgw).
        data: Folder containing dgm1/, hand/ and twi/.
        dom_tifs: DOM1 GeoTIFF contents of the sample's tile (for veg).
        out: Output folder, default the sample folder.
        channels: Terrain channels to write.

    Returns:
        Dict channel -> scaling info.
    """
    sample, out = pathlib.Path(sample), pathlib.Path(out or sample)
    pgw = sample / "rgb.pgw"
    transform = grid.sample_transform(pgw)
    with Image.open(sample / "rgb.png") as im:
        shape = im.size[::-1]
    e, n = grid.tile_of(sample)
    arrays = {}
    for name, folder in (("dem", "dgm1"), ("hand", "hand"), ("twi", "twi")):
        if name != "dem" and name not in channels:
            continue
        with rasterio.open(
            pathlib.Path(data) / folder / f"{folder}_32_{e}_{n}_2_bw.tif"
        ) as src:
            arrays[name] = fill_seam(resample(src, transform, shape))
    if "veg" in channels:
        dsm = np.full(shape, np.nan, dtype="float32")
        for tif in dom_tifs:
            with MemoryFile(tif) as mem, mem.open() as src:
                part = resample(src, transform, shape)
            dsm = np.where(np.isnan(dsm), part, dsm)
        arrays["veg"] = np.maximum(fill_seam(dsm) - arrays["dem"], 0)
    arrays = {k: arrays[k] for k in TERRAIN if k in channels}

    dem_range = (
        (float(np.nanmin(arrays["dem"])), float(np.nanmax(arrays["dem"])))
        if "dem" in arrays
        else None
    )
    ranges = {
        "dem": dem_range,
        "hand": (0.0, HAND_MAX),
        "twi": (TWI_MIN, TWI_MAX),
        "veg": (0.0, VEG_MAX),
    }
    scaling = {}
    for name, arr in arrays.items():
        lo, hi = ranges[name]
        to_png(arr, lo, hi, out / f"{name}.png", pgw)
        scaling[name] = {
            "min": round(lo, 2),
            "max": round(hi, 2),
            "unit": "index" if name == "twi" else "m",
            "data_min": round(float(np.nanmin(arr)), 2),
            "data_max": round(float(np.nanmax(arr)), 2),
            "nodata_pct": round(float(np.isnan(arr).mean() * 100), 2),
        }
    (out / "channels.json").write_text(
        json.dumps(
            {
                "sample": sample.name,
                "size_px": list(shape),
                "pixel_m": 0.2,
                "channels": ["rgb.png (3)"]
                + (["nir.png"] if (sample / "nir.png").exists() else [])
                + [f"{c}.png" for c in arrays],
                "scaling": scaling,
            },
            indent=2,
        )
    )
    return scaling


def process_tile(tile, tile_samples, data, channels=TERRAIN, dom_zip=None):
    """Adds the terrain channels to all samples of one 2 km tile.

    Args:
        tile: (E, N) of the tile in km.
        tile_samples: Sample folders in the tile.
        data: Folder containing dgm1/, hand/ and twi/.
        channels: Terrain channels to write.
        dom_zip: Downloaded DOM1 zip; downloaded now if missing.

    Returns:
        Tuple (log lines, number of samples done).
    """
    e, n = tile
    dom_tifs = []
    if "veg" in channels:
        try:
            dom_tifs = (
                dom1_from_zip(dom_zip)
                if dom_zip and pathlib.Path(dom_zip).exists()
                else fetch_dom1(e, n)
            )
        except Exception as err:
            return [f"tile {e}_{n}: FAILED DOM1 download ({err}), skipped"], 0
    lines, ok = [f"tile {e}_{n}"], 0
    for s in tile_samples:
        try:
            scaling = add_channels(s, data, dom_tifs, channels=channels)
            ok += 1
            nodata = max(v["nodata_pct"] for v in scaling.values())
            lines.append(
                f"  {s.name}: ok"
                + (f", up to {nodata:.1f}% no data" if nodata else "")
            )
        except Exception as err:
            lines.append(f"  {s.name}: FAILED {type(err).__name__}: {err}")
    return lines, ok


def main():
    """Adds terrain channels to the given or all dataset samples."""
    p = argparse.ArgumentParser()
    p.add_argument(
        "samples",
        nargs="*",
        help="sample folders or names in --dataset (default: all)",
    )
    p.add_argument("--dataset", default=str(paths.DATASET_DIR))
    p.add_argument(
        "--data",
        default=str(paths.DATA_DIR),
        help="folder containing dgm1/, hand/, twi/",
    )
    p.add_argument(
        "--copy-to",
        help="single sample: write a complete copy (with masks) there",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=4,
        help="tiles processed in parallel (~1 GB memory each)",
    )
    p.add_argument(
        "--redo",
        action="store_true",
        help="also process samples that have channels.json",
    )
    args = p.parse_args()

    dataset = pathlib.Path(args.dataset)
    samples = [
        pathlib.Path(s) if pathlib.Path(s).is_dir() else dataset / s
        for s in args.samples
    ] or sorted(d for d in dataset.iterdir() if (d / "rgb.pgw").exists())
    if args.copy_to:
        out = pathlib.Path(args.copy_to)
        out.mkdir(parents=True, exist_ok=True)
        for f in samples[0].iterdir():
            if f.suffix in (".png", ".pgw", ".csv"):
                shutil.copy(f, out / f.name)
        print(
            add_channels(
                samples[0],
                args.data,
                fetch_dom1(*grid.tile_of(samples[0])),
                out,
            )
        )
        return

    todo = [
        s for s in samples if args.redo or not (s / "channels.json").exists()
    ]
    by_tile = collections.defaultdict(list)
    for s in todo:
        by_tile[grid.tile_of(s)].append(s)
    print(
        f"{len(samples)} samples, {len(todo)} to process in {len(by_tile)} "
        "tiles",
        flush=True,
    )
    t0, done = time.monotonic(), 0
    jobs = [
        (tile, tile_samples, args.data)
        for tile, tile_samples in sorted(by_tile.items())
    ]
    with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
        for k, (lines, n_ok) in enumerate(ex.map(process_tile, *zip(*jobs)), 1):
            done += n_ok
            eta = (time.monotonic() - t0) / k * (len(jobs) - k) / 60
            print(
                "\n".join(lines)
                + f"\n[{k}/{len(jobs)}] {done} samples done, ETA {eta:.0f} min",
                flush=True,
            )


if __name__ == "__main__":
    main()
