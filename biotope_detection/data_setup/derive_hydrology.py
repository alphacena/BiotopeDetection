"""Derives HAND and TWI from the DGM1 terrain tiles.

HAND (height above nearest drainage): height of each cell above the mapped
stream cell it drains to (D8 flow on a conditioned DEM with streams burned in).
TWI (topographic wetness index): ln(a / tan(slope)) from D-infinity flow
accumulation. Tiles are processed in blocks with a margin of neighbouring
tiles, because flow routing needs the upstream terrain. Output: one float32
GeoTIFF per 2 km tile in <out>/hand and <out>/twi (LERC compressed).

Usage:
    python -m biotope_detection.data_setup.derive_hydrology [--watch]
"""

import argparse
import pathlib
import subprocess
import tempfile
import time

import geopandas as gpd
import numpy as np
import rasterio
from numba import njit
from rasterio.features import rasterize
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from scipy.spatial import cKDTree

from biotope_detection import paths

TILE = 2000  # m
BURN = 2.0  # m that mapped streams are lowered before flow routing
NODATA = -32768.0  # for WhiteboxTools, which does not handle NaN as no data

# WhiteboxTools D8 pointer codes and their (row, col) steps
D8_CODES = np.array([1, 2, 4, 8, 16, 32, 64, 128])
D8_DROW = np.array([-1, 0, 1, 1, 1, 0, -1, -1])
D8_DCOL = np.array([1, 1, 1, 0, -1, -1, -1, 0])


@njit(cache=True)
def drain_height(ptr, z, stream):
    """Finds the height of the stream cell each cell drains to.

    Args:
        ptr: WhiteboxTools D8 pointer grid.
        z: Terrain heights.
        stream: Boolean stream mask.

    Returns:
        float32 grid of drainage heights, NaN where no stream is reached.
    """
    h, w = ptr.shape
    out = np.full((h, w), np.nan, dtype=np.float32)
    done = np.zeros((h, w), dtype=np.bool_)
    path_r = np.empty(
        1 << 20, dtype=np.int64
    )  # grown on demand; paths are rarely that long
    path_c = np.empty(1 << 20, dtype=np.int64)
    for r0 in range(h):
        for c0 in range(w):
            if done[r0, c0]:
                continue
            n, r, c, base = 0, r0, c0, np.nan
            while True:
                if done[r, c]:
                    base = out[r, c]
                    break
                if n == path_r.size:
                    path_r = np.concatenate((path_r, np.empty_like(path_r)))
                    path_c = np.concatenate((path_c, np.empty_like(path_c)))
                path_r[n], path_c[n] = r, c
                n += 1
                if stream[r, c]:
                    base = z[r, c]
                    break
                k = -1
                for i in range(8):
                    if D8_CODES[i] == ptr[r, c]:
                        k = i
                if k < 0 or np.isnan(z[r, c]):
                    break
                r, c = r + D8_DROW[k], c + D8_DCOL[k]
                if r < 0 or r >= h or c < 0 or c >= w:
                    break
            for i in range(n):
                out[path_r[i], path_c[i]] = base
                done[path_r[i], path_c[i]] = True
    return out


def block_of(e, n, block):
    """Finds the block containing a tile.

    Args:
        e: Tile easting in km.
        n: Tile northing in km.
        block: Tiles per block side.

    Returns:
        (E, N) of the block's lower-left tile.
    """
    return (e - 1) // (2 * block) * (2 * block) + 1, n // (2 * block) * (
        2 * block
    )


def window_tiles(be, bn, block, ring):
    """Lists the tiles of a block's processing window (block + margin).

    Args:
        be: Block easting in km.
        bn: Block northing in km.
        block: Tiles per block side.
        ring: Margin in tiles.

    Returns:
        List of (E, N).
    """
    return [
        (e, n)
        for e in range(be - 2 * ring, be + 2 * (block + ring), 2)
        for n in range(bn - 2 * ring, bn + 2 * (block + ring), 2)
    ]


def tile_path(folder, prefix, e, n):
    """Builds the file path of a 2 km tile.

    Args:
        folder: Folder of the product.
        prefix: Product name (dgm1, hand, twi).
        e: Tile easting in km.
        n: Tile northing in km.

    Returns:
        Path of the GeoTIFF.
    """
    return folder / f"{prefix}_32_{e}_{n}_2_bw.tif"


def write_tif(arr, path, e, n, max_error):
    """Writes a 2 km tile as LERC-compressed float32 GeoTIFF.

    Args:
        arr: Tile array (2000 x 2000).
        path: Target file.
        e: Tile easting in km.
        n: Tile northing in km.
        max_error: Maximum compression error.
    """
    tmp = path.with_name(path.name + ".part")
    with rasterio.open(
        tmp,
        "w",
        driver="GTiff",
        width=TILE,
        height=TILE,
        count=1,
        dtype="float32",
        crs="EPSG:25832",
        transform=from_origin(e * 1000, n * 1000 + TILE, 1, 1),
        nodata=np.nan,
        tiled=True,
        compress="lerc_zstd",
        max_z_error=max_error,
    ) as dst:
        dst.write(arr.astype("float32"), 1)
    tmp.rename(path)


def process_block(
    be,
    bn,
    block,
    ring,
    dgm,
    water,
    out,
    tiles,
    hand_error,
    twi_error,
    breach_timeout=600,
):
    """Computes HAND and TWI for the tiles of one block.

    Args:
        be: Block easting in km.
        bn: Block northing in km.
        block: Tiles per block side.
        ring: Margin in tiles.
        dgm: DGM1 folder.
        water: Water network GeoPackage.
        out: Output folder.
        tiles: Tiles to write.
        hand_error: Maximum compression error of HAND in m.
        twi_error: Maximum compression error of TWI.
        breach_timeout: Seconds before falling back to fast breaching.

    Returns:
        Number of tiles written.
    """
    # Heavy; only needed here.
    import whitebox  # pylint: disable=import-outside-toplevel

    x0, y0 = (be - 2 * ring) * 1000, (bn - 2 * ring) * 1000
    size = (block + 2 * ring) * TILE
    bounds = (x0, y0, x0 + size, y0 + size)
    sources = [
        rasterio.open(tile_path(dgm, "dgm1", e, n))
        for e, n in window_tiles(be, bn, block, ring)
        if tile_path(dgm, "dgm1", e, n).exists()
    ]
    dem, transform = merge(sources, bounds=bounds, nodata=np.nan)
    for s in sources:
        s.close()
    dem = dem[0]
    valid = ~np.isnan(dem)

    streams = gpd.read_file(water, layer="streams", bbox=bounds)
    areas = gpd.read_file(water, layer="water_areas", bbox=bounds)
    shapes = [(g, 1) for g in streams.geometry] + [
        (g, 1) for g in areas.geometry
    ]
    stream = (
        rasterize(
            shapes,
            out_shape=dem.shape,
            transform=transform,
            all_touched=True,
            dtype="uint8",
        ).astype(bool)
        if shapes
        else np.zeros(dem.shape, bool)
    )
    stream &= valid
    del streams, areas, shapes

    # arrays are float32 and updated in place where possible: memory grows with
    # the window area
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = pathlib.Path(tmp)
        profile = dict(
            driver="GTiff",
            width=dem.shape[1],
            height=dem.shape[0],
            count=1,
            dtype="float32",
            crs="EPSG:25832",
            transform=transform,
            nodata=NODATA,
        )
        with rasterio.open(tmp / "dem.tif", "w", **profile) as dst:
            dst.write(np.where(valid, dem, np.float32(NODATA)), 1)
        with rasterio.open(tmp / "burned.tif", "w", **profile) as dst:
            dst.write(
                np.where(
                    valid, dem - np.float32(BURN) * stream, np.float32(NODATA)
                ),
                1,
            )
        wbt = whitebox.WhiteboxTools()
        wbt.set_verbose_mode(False)
        wbt.set_working_dir(str(tmp))
        # least-cost breaching can run for hours in large flat areas next to no-
        # data (state border):
        # stop it after breach_timeout seconds and use the fast breaching
        # (fill_depressions needed 25 GB there)
        exe = str(pathlib.Path(wbt.exe_path) / wbt.exe_name)
        try:
            subprocess.run(
                [
                    exe,
                    "--run=BreachDepressionsLeastCost",
                    f"--wd={tmp}",
                    "--dem=burned.tif",
                    "--output=cond.tif",
                    "--dist=200",
                    "--fill",
                ],
                timeout=breach_timeout,
                check=True,
                capture_output=True,
            )
        except (
            subprocess.TimeoutExpired,
            subprocess.CalledProcessError,
        ) as err:
            reason = (
                f"took > {breach_timeout} s"
                if isinstance(err, subprocess.TimeoutExpired)
                else "crashed: "
                + (err.stderr or b"").decode(errors="replace").strip()[-300:]
            )
            print(
                f"  block {be}_{bn}: least-cost breaching {reason}, using fast "
                "breaching instead",
                flush=True,
            )
            (tmp / "cond.tif").unlink(missing_ok=True)
            wbt.breach_depressions(
                "burned.tif", "cond.tif", fill_pits=True
            )  # Lindsay 2016, far less memory than filling
        wbt.d8_pointer("cond.tif", "d8.tif")
        wbt.d_inf_flow_accumulation(
            "cond.tif", "sca.tif", out_type="Specific Contributing Area"
        )
        wbt.slope("dem.tif", "slope.tif", units="degrees")
        for name in ("cond.tif", "d8.tif", "sca.tif", "slope.tif"):
            if not (tmp / name).exists():
                raise RuntimeError(f"WhiteboxTools did not write {name}")
        with rasterio.open(tmp / "d8.tif") as src:
            ptr = src.read(1).astype(np.int32)
        hand = drain_height(
            ptr, dem, stream
        )  # drainage height for now, HAND after the subtraction
        del ptr
        unresolved = np.nonzero(valid & np.isnan(hand))
        if unresolved[0].size and stream.any():
            nearest = cKDTree(np.column_stack(np.nonzero(stream))).query(
                np.column_stack(unresolved)
            )[1]
            rows, cols = np.nonzero(stream)
            hand[unresolved] = dem[rows[nearest], cols[nearest]]
            del nearest, rows, cols
        del unresolved
        np.subtract(dem, hand, out=hand)

        with rasterio.open(tmp / "sca.tif") as src:
            twi = src.read(1)
        with rasterio.open(tmp / "slope.tif") as src:
            slope = src.read(1)
        twi[twi <= 0] = np.nan
        np.maximum(slope, 0.1, out=slope)
        np.tan(np.radians(slope, out=slope), out=slope)
        np.divide(twi, slope, out=twi)
        np.log(twi, out=twi)
        del slope
    twi[~valid] = np.nan

    written = 0
    for i in range(block):
        for j in range(block):
            e, n = be + 2 * i, bn + 2 * j
            if (e, n) not in tiles or not tile_path(dgm, "dgm1", e, n).exists():
                continue
            rows = slice(
                size - (2 * ring + 2 * j + 2) * 1000,
                size - (2 * ring + 2 * j) * 1000,
            )
            cols = slice(
                (2 * ring + 2 * i) * 1000, (2 * ring + 2 * i + 2) * 1000
            )
            write_tif(
                hand[rows, cols],
                tile_path(out / "hand", "hand", e, n),
                e,
                n,
                hand_error,
            )
            write_tif(
                twi[rows, cols],
                tile_path(out / "twi", "twi", e, n),
                e,
                n,
                twi_error,
            )
            written += 1
    return written


def scan(tiles, expected, dgm, out, block, ring):
    """Finds blocks that are ready to process.

    Args:
        tiles: Requested tiles.
        expected: Tiles that exist on the server.
        dgm: DGM1 folder.
        out: Output folder.
        block: Tiles per block side.
        ring: Margin in tiles.

    Returns:
        Tuple (ready blocks, number of blocks waiting for DGM1 tiles).
    """
    ready, waiting = [], 0
    for be, bn in sorted({block_of(e, n, block) for e, n in tiles}):
        members = [
            (be + 2 * i, bn + 2 * j) for i in range(block) for j in range(block)
        ]
        # only tiles in the requested area are written, so only those count as
        # done
        if all(
            tile_path(out / "twi", "twi", e, n).exists()
            for e, n in members
            if (e, n) in expected and (e, n) in tiles
        ):
            continue
        if all(
            tile_path(dgm, "dgm1", e, n).exists()
            for e, n in window_tiles(be, bn, block, ring)
            if (e, n) in expected
        ):
            ready.append((be, bn))
        else:
            waiting += 1
    return ready, waiting


def main():
    """Processes all ready blocks, optionally waiting for new ones."""
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--lonlat",
        nargs=4,
        type=float,
        metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"),
    )
    g.add_argument(
        "--utm",
        nargs=4,
        type=float,
        metavar=("X_MIN", "Y_MIN", "X_MAX", "Y_MAX"),
    )
    p.add_argument("--dgm", default=str(paths.DATA_DIR / "dgm1"))
    p.add_argument(
        "--water", default=str(paths.DATA_DIR / "Gewaesser" / "gewaesser.gpkg")
    )
    p.add_argument("--out", default=str(paths.DATA_DIR))
    p.add_argument("--block", type=int, default=6, help="tiles per block side")
    p.add_argument(
        "--ring", type=int, default=2, help="margin around a block in tiles"
    )
    p.add_argument(
        "--hand-error",
        type=float,
        default=0.05,
        help="max. compression error of HAND in m",
    )
    p.add_argument(
        "--twi-error",
        type=float,
        default=0.05,
        help="max. compression error of TWI",
    )
    p.add_argument(
        "--breach-minutes",
        type=float,
        default=10,
        help="fall back to fast breaching after this many minutes",
    )
    p.add_argument(
        "--watch",
        action="store_true",
        help="keep waiting for blocks while the DGM1 download runs",
    )
    p.add_argument(
        "--poll-minutes",
        type=float,
        default=2,
        help="--watch: wait between checks",
    )
    p.add_argument(
        "--idle-minutes",
        type=float,
        default=60,
        help="--watch: stop after this long without progress",
    )
    args = p.parse_args()

    dgm, out, water = (
        pathlib.Path(args.dgm),
        pathlib.Path(args.out),
        pathlib.Path(args.water),
    )
    if not water.exists():
        raise SystemExit(f"{water} not found, run download_water.py first")
    for sub in ("hand", "twi"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    tiles = {
        tuple(map(int, line.split()))
        for line in (dgm / "tiles.txt").read_text().splitlines()
    }
    all_tiles = set(tiles)
    if args.lonlat or args.utm:
        x0, y0, x1, y1 = (
            transform_bounds("EPSG:4326", "EPSG:25832", *args.lonlat)
            if args.lonlat
            else args.utm
        )
        tiles = {
            (e, n)
            for e, n in tiles
            if e * 1000 < x1
            and e * 1000 + TILE > x0
            and n * 1000 < y1
            and n * 1000 + TILE > y0
        }

    t0, n_blocks, n_tiles, failed, last_progress = (
        time.monotonic(),
        0,
        0,
        set(),
        time.monotonic(),
    )
    while True:
        # re-read every round: the download adds tiles the server does not have
        missing_file = dgm / "missing.txt"
        missing = (
            {
                tuple(map(int, t.split("_")))
                for t in missing_file.read_text().split()
            }
            if missing_file.exists()
            else set()
        )
        ready, waiting = scan(
            tiles, all_tiles - missing, dgm, out, args.block, args.ring
        )
        ready = [
            b for b in ready if b not in failed
        ]  # failed blocks are retried on the next run
        print(
            f"{len(ready)} block(s) ready, {waiting} waiting for DGM1 tiles",
            flush=True,
        )
        if not ready:
            idle = (time.monotonic() - last_progress) / 60
            if not args.watch or not waiting or idle > args.idle_minutes:
                break
            time.sleep(args.poll_minutes * 60)
            continue
        for be, bn in ready:
            try:
                n_tiles += process_block(
                    be,
                    bn,
                    args.block,
                    args.ring,
                    dgm,
                    water,
                    out,
                    tiles,
                    args.hand_error,
                    args.twi_error,
                    args.breach_minutes * 60,
                )
                status = "ok"
            except Exception as err:
                failed.add((be, bn))
                status = f"FAILED: {type(err).__name__}: {err}"
            n_blocks += 1
            last_progress = time.monotonic()
            left = len(ready) + waiting - (ready.index((be, bn)) + 1)
            print(
                f"block {be}_{bn}: {status} | {n_tiles} tiles done, {left} "
                "blocks left, "
                f"ETA {(last_progress - t0) / n_blocks * left / 3600:.1f} h "
                "(if the download keeps up)",
                flush=True,
            )
    print(
        f"finished: {n_blocks} block(s), {n_tiles} tiles, {len(failed)} failed"
    )


if __name__ == "__main__":
    main()
