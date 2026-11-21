"""Downloads the complete DGM1 terrain model (1 m) of Baden-Württemberg.

Every 2 km tile intersecting the state boundary (9361 tiles) is fetched from
the LGL portal and stored as a lossless float32 GeoTIFF in <out>
(~62 GB). Resumable: existing tiles are skipped, tiles missing on the server
go to missing.txt, failed ones to failed.txt and are retried on the next run.

Usage:
    python -m biotope_detection.data_setup.download_dgm1 [--out data/dgm1]
"""

import argparse
import io
import json
import pathlib
import time
import urllib.error
import urllib.request
import zipfile

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from rasterio.transform import from_origin
from shapely.geometry import box

from biotope_detection import grid
from biotope_detection import paths
from biotope_detection.data_setup import download_tiles

BUNDESLAND_URL = "https://ogcapi.lgl-bw.de/beta/ldproxy/bundesland/collections/v_bundesland/items?f=json"


def bw_boundary():
    """Fetches the Baden-Württemberg boundary from the LGL OGC API.

    Returns:
        Shapely geometry in EPSG:25832.
    """
    with urllib.request.urlopen(BUNDESLAND_URL) as r:
        features = json.load(r)["features"]
    return shapely.union_all(
        gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
        .to_crs("EPSG:25832")
        .geometry
    )


def bw_tiles():
    """Lists all 2 km tiles intersecting Baden-Württemberg.

    Returns:
        List of (E, N) in km.
    """
    bw = bw_boundary()
    return [
        (e, n)
        for e, n in grid.tiles_for_bbox(*bw.bounds)
        if bw.intersects(
            box(
                e * 1000,
                n * 1000,
                e * 1000 + grid.TILE_M,
                n * 1000 + grid.TILE_M,
            )
        )
    ]


def fetch(url, timeout=120):
    """Downloads a URL into memory and checks its length.

    Args:
        url: Source URL.
        timeout: Seconds without data before giving up.

    Returns:
        Response body (bytes).

    Raises:
        IOError: Fewer bytes arrived than announced.
    """
    with urllib.request.urlopen(url, timeout=timeout) as r:
        expected = int(r.headers.get("Content-Length", 0))
        data = r.read()
    if expected and len(data) != expected:
        raise IOError(f"truncated: {len(data)} of {expected} bytes")
    return data


def convert(data, e, n, dest, metadata):
    """Merges the four 1 km .xyz files of a DGM1 zip into one GeoTIFF.

    Args:
        data: Zip file content.
        e: Tile easting in km.
        n: Tile northing in km.
        dest: Target GeoTIFF.
        metadata: CSV collecting the survey metadata of all tiles.
    """
    heights = np.full((2000, 2000), np.nan, dtype="float32")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for member in z.namelist():
            if member.endswith(".xyz"):
                sub, transform = download_tiles.read_xyz(member, z.open(member))
                row, col = (
                    round((n * 1000 + 2000 - transform.f)),
                    round(transform.c - e * 1000),
                )
                heights[row : row + 1000, col : col + 1000] = sub
            elif member.endswith(".csv"):
                lines = z.read(member).decode("utf-8").strip().splitlines()
                if not metadata.exists():
                    metadata.write_text(lines[0] + "\n")
                with open(metadata, "a") as f:
                    f.write("\n".join(lines[1:]) + "\n")
    tmp = dest.with_name(dest.name + ".part")
    with rasterio.open(
        tmp,
        "w",
        driver="GTiff",
        width=2000,
        height=2000,
        count=1,
        dtype="float32",
        crs="EPSG:25832",
        transform=from_origin(e * 1000, n * 1000 + 2000, 1, 1),
        nodata=np.nan,
        tiled=True,
        compress="deflate",
        predictor=3,
    ) as dst:
        dst.write(heights, 1)
    tmp.rename(dest)


def main():
    """Downloads all missing DGM1 tiles."""
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(paths.DATA_DIR / "dgm1"))
    p.add_argument(
        "--limit",
        type=int,
        help="only process the first N missing tiles (for testing)",
    )
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--min-free-gb", type=float, default=5)
    args = p.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tile_list = out / "tiles.txt"
    if not tile_list.exists():
        print("computing tile list from the state boundary")
        tile_list.write_text("".join(f"{e} {n}\n" for e, n in bw_tiles()))
    tiles = [
        tuple(map(int, line.split()))
        for line in tile_list.read_text().splitlines()
    ]
    missing_file, failed_file, metadata = (
        out / "missing.txt",
        out / "failed.txt",
        out / "metadata.csv",
    )
    missing = (
        set(missing_file.read_text().split())
        if missing_file.exists()
        else set()
    )
    failed_file.unlink(missing_ok=True)  # failures of earlier runs are retried

    todo = [
        (e, n)
        for e, n in tiles
        if f"{e}_{n}" not in missing
        and not (out / f"dgm1_32_{e}_{n}_2_bw.tif").exists()
    ]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(tiles)} tiles in Baden-Wuerttemberg, {len(todo)} to download")

    t_start, n_ok, n_failed, mb = time.monotonic(), 0, 0, 0.0
    for k, (e, n) in enumerate(todo, 1):
        name = f"dgm1_32_{e}_{n}_2_bw"
        for attempt in range(args.retries + 1):
            try:
                data = fetch(f"{download_tiles.DGM1_URL}/{name}.zip")
                convert(data, e, n, out / f"{name}.tif", metadata)
                n_ok, mb = n_ok + 1, mb + len(data) / 1e6
                status = "ok"
                break
            except urllib.error.HTTPError as err:
                if err.code == 404:
                    with open(missing_file, "a") as f:
                        f.write(f"{e}_{n}\n")
                    status = "not on server"
                    break
                error = f"HTTP {err.code}"
            except (
                Exception
            ) as err:  # timeouts, resets, truncated or corrupt zips
                error = f"{type(err).__name__}: {err}"
            if attempt < args.retries:
                wait = 2**attempt * 5
                print(f"  {name}: {error}, retry in {wait} s")
                time.sleep(wait)
        else:
            with open(failed_file, "a") as f:
                f.write(f"{e}_{n} {error}\n")
            n_failed += 1
            status = f"FAILED ({error})"
        elapsed = time.monotonic() - t_start
        eta = elapsed / k * (len(todo) - k)
        print(
            f"[{k}/{len(todo)}] {name}: {status} | "
            f"{mb / elapsed if elapsed else 0:.1f} MB/s, "
            f"ETA {eta / 3600:.1f} h"
        )

    n_missing = (
        len(missing_file.read_text().split()) if missing_file.exists() else 0
    )
    print(
        f"done: {n_ok} downloaded, {n_failed} failed (see {failed_file}), "
        f"{n_missing} not on server"
    )


if __name__ == "__main__":
    main()
