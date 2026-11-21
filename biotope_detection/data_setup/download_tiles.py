r"""Downloads LGL tiles and turns them into training samples.

For a bounding box: DOP20 aerial images (RGB or RGBI), DOM1 surface model and
the ALKIS cadastre (land use) of every Gemarkung touching the tiles, all from
the LGL Open GeoData portal (https://opengeodata.lgl-bw.de). Each 1 km DOP20
image becomes a sample folder in <out>/dataset/<name>/ with rgb.png, nir.png,
mask_landuse.png, mask_biotope.png, mask.png (training labels) and the terrain
channels (channels.py). Processed tiles are listed in tiles.txt and skipped.

Usage (bounding box in WGS84 or in EPSG:25832):
    python -m biotope_detection.data_setup.download_tiles --lonlat \
        8.82 49.47 8.85 49.49
    python -m biotope_detection.data_setup.download_tiles --utm \
        487000 5480000 489000 5482000
"""

import argparse
import fcntl
import json
import pathlib
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

from biotope_detection import annotations
from biotope_detection import grid
from biotope_detection import paths
from biotope_detection.data_setup import channels

DOP20_URL = "https://opengeodata.lgl-bw.de/data/dop20"
DGM1_URL = "https://opengeodata.lgl-bw.de/data/dgm"
DOM1_URL = channels.DOM1_URL
ALKIS_URL = "https://opengeodata.lgl-bw.de/data/alkis"
GEMARKUNG_URL = "https://ogcapi.lgl-bw.de/beta/ldproxy/gemarkung/collections/v_al_gemarkung/items"


def gemarkungen_for_bbox(lon_min, lat_min, lon_max, lat_max):
    """Looks up the Gemarkungen intersecting a WGS84 bounding box.

    Args:
        lon_min: Minimum longitude.
        lat_min: Minimum latitude.
        lon_max: Maximum longitude.
        lat_max: Maximum latitude.

    Returns:
        Sorted list of (number, name).
    """
    query = urllib.parse.urlencode(
        {
            "bbox": f"{lon_min},{lat_min},{lon_max},{lat_max}",
            "limit": 1000,
            "f": "json",
            "skipGeometry": "true",
            "properties": "gemarkung_id,gemarkung_name",
        }
    )
    with urllib.request.urlopen(f"{GEMARKUNG_URL}?{query}") as r:
        features = json.load(r)["features"]
    return sorted(
        (
            int(f["properties"]["gemarkung_id"]),
            f["properties"]["gemarkung_name"],
        )
        for f in features
    )


def download(url, dest):
    """Downloads a URL to a file with progress output.

    Args:
        url: Source URL.
        dest: Target file; written via a .part file.
    """
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(
                    f"\r  {done / 1e6:.0f}/{total / 1e6:.0f} MB",
                    end="",
                    flush=True,
                )
    print()
    tmp.rename(dest)


def fetch_zip(url, name, out, dry_run):
    """Downloads and extracts a zip, then deletes the zip.

    Args:
        url: Zip URL.
        name: Folder name below out.
        out: Parent folder.
        dry_run: Only check availability.

    Returns:
        Extracted folder, or None if not available or dry_run.
    """
    tile_dir = out / name
    if tile_dir.exists():
        print(f"{name}: already present, skipping")
        return tile_dir
    try:
        if dry_run:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req) as r:
                print(
                    f"{name}: available "
                    f"({int(r.headers['Content-Length']) / 1e6:.0f} MB)"
                )
            return
        print(f"{name}: downloading")
        zip_path = out / f"{name}.zip"
        download(url, zip_path)
    except urllib.error.HTTPError as err:
        print(
            f"{name}: not available (HTTP {err.code}, outside "
            "Baden-Wuerttemberg?)"
        )
        return None

    tmp_dir = tile_dir.with_name(name + ".extracting")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp_dir)
    # flatten a single top-level folder inside the zip, if present; loose top-
    # level files
    # next to it (some DOP20 zips have e.g. Meta-ATKIS_DOP20.txt) are moved into
    # it
    entries = list(tmp_dir.iterdir())
    dirs = [e for e in entries if e.is_dir()]
    src = tmp_dir
    if len(dirs) == 1:
        src = dirs[0]
        for e in entries:
            if e != src and not (src / e.name).exists():
                shutil.move(e, src / e.name)
    shutil.move(src, tile_dir)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    zip_path.unlink()
    print(f"  extracted to {tile_dir}")
    return tile_dir


def convert_alkis(alkis_dir):
    """Replaces an extracted ALKIS NAS folder by a land use GeoPackage.

    Args:
        alkis_dir: Folder with the NAS XML file.
    """
    gpkg = alkis_dir.with_name(
        alkis_dir.name + ".gpkg"
    )  # not with_suffix: names like "St. Ilgen"
    tmp = (
        alkis_dir / gpkg.name
    )  # written inside the folder, so a crash leaves no half file behind
    print(f"{alkis_dir.name}: converting to {gpkg.name}")
    landuse = annotations.nas_to_landuse(next(alkis_dir.glob("*.xml")))
    landuse.to_file(tmp, driver="GPKG", layer="landuse")
    tmp.rename(gpkg)
    shutil.rmtree(alkis_dir)


def write_png(arr, path, tfw, pal=None):
    """Writes an array as georeferenced PNG.

    Args:
        arr: Image array.
        path: Target PNG.
        tfw: World file copied as .pgw.
        pal: Palette for a "P" image, or None.
    """
    img = Image.fromarray(arr, mode="P" if pal else None)
    if pal:
        img.putpalette(pal)
    tmp = path.with_name(
        path.name + ".part"
    )  # an interrupted run leaves no truncated png
    img.save(tmp, format="PNG", optimize=True)
    tmp.rename(path)
    shutil.copy(tfw, path.with_suffix(".pgw"))


def read_xyz(xyz, f=None):
    """Grids a 1 km DGM1 .xyz file (1 m cell centres).

    Args:
        xyz: File name (encodes the tile position).
        f: Optional open file, e.g. a member of a zip.

    Returns:
        Tuple (float32 array (1000, 1000), affine transform).
    """
    _, _, e, n = pathlib.Path(xyz).stem.split("_")[:4]
    x0, y1 = int(e) * 1000, (int(n) + 1) * 1000
    p = pd.read_csv(f or xyz, sep=r"\s+", header=None, names=["x", "y", "z"])
    heights = np.full(
        (1000, 1000), np.nan, dtype="float32"
    )  # points outside BW are missing
    heights[(y1 - p["y"]).astype(int), (p["x"] - x0).astype(int)] = p["z"]
    return heights, from_origin(x0, y1, 1, 1)


def make_samples(tile_dir, landuse_dir, biotope_dir, dataset):
    """Writes images and masks for every 1 km GeoTIFF of a tile.

    Args:
        tile_dir: Extracted DOP20 tile.
        landuse_dir: Folder with the land use GeoPackages.
        biotope_dir: Folder with the LUBW biotope shapefiles.
        dataset: Dataset folder.

    Returns:
        Sample folders of the tile.
    """
    tifs = sorted(tile_dir.glob("*.tif"))
    todo = [
        t for t in tifs if not (dataset / t.stem / "mask_biotope.png").exists()
    ]
    if not todo:
        return [dataset / t.stem for t in tifs]
    with rasterio.open(tifs[0]) as src:
        bounds = list(src.bounds)
    for t in tifs[1:]:
        with rasterio.open(t) as src:
            b = src.bounds
        bounds = [
            min(bounds[0], b.left),
            min(bounds[1], b.bottom),
            max(bounds[2], b.right),
            max(bounds[3], b.top),
        ]
    bounds = tuple(bounds)
    print(f"{tile_dir.name}: generating {len(todo)} sample(s)")
    landuse_shapes = annotations.landuse_shapes(
        landuse_dir, bounds
    )  # with border zones (annotations.py)
    biotope_shapes = []
    if biotope_dir.exists():
        bio = annotations.load_biotopes(biotope_dir, bounds).dropna(
            subset=["BIOTOPTY01"]
        )
        bio = bio.assign(area=bio.area).sort_values(
            "area", ascending=False
        )  # small biotopes drawn on top
        biotope_shapes = [
            (geom, 100 + int(code))
            for geom, code in zip(bio.geometry, bio["BIOTOPTY01"])
        ]
    else:
        print(f"  {biotope_dir} not found, biotope masks stay empty")

    pal, label_pal = (
        annotations.palette(),
        annotations.palette(annotations.LABELS),
    )
    for t in todo:
        sample = dataset / t.stem
        sample.mkdir(exist_ok=True)
        tfw = t.with_suffix(".tfw")
        with rasterio.open(t) as src:
            bands = src.read()  # file band order: R, G, B, NIR
            shape, transform = (src.height, src.width), src.transform
        write_png(np.moveaxis(bands[:3], 0, -1), sample / "rgb.png", tfw)
        if len(bands) > 3:
            write_png(bands[3], sample / "nir.png", tfw)
        if t.with_suffix(".csv").exists():
            shutil.copy(t.with_suffix(".csv"), sample / "metadata.csv")
        masks = {
            kind: rasterize(
                shapes,
                out_shape=shape,
                transform=transform,
                fill=0,
                dtype="uint8",
            )
            if shapes
            else np.zeros(shape, dtype="uint8")
            for kind, shapes in (
                ("landuse", landuse_shapes),
                ("biotope", biotope_shapes),
            )
        }
        write_png(masks["landuse"], sample / "mask_landuse.png", tfw, pal)
        write_png(
            annotations.combine_masks(masks["landuse"], masks["biotope"]),
            sample / "mask.png",
            tfw,
            label_pal,
        )
        # biotope mask last: its presence marks the sample as complete
        write_png(masks["biotope"], sample / "mask_biotope.png", tfw, pal)
        print(f"  {t.stem}")
    return [dataset / t.stem for t in tifs]


def main():
    """Downloads and processes the tiles of a bounding box."""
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
    p.add_argument(
        "--channels",
        default="red,green,blue,twi,veg",
        help="input channels to produce, from red,green,blue,nir,dem,hand,"
        "twi,veg; without nir the smaller RGB DOP20 is downloaded",
    )
    p.add_argument(
        "--stage",
        choices=["all", "download", "process"],
        default="all",
        help="download: only fetch ALKIS, DOP20 and DOM1 (raw tile stays "
        "on disk); process: only make samples and channels from a "
        "downloaded raw tile",
    )
    p.add_argument("--out", default=str(paths.DATA_DIR))
    p.add_argument("--landuse-out", default=str(paths.LANDUSE_DIR))
    p.add_argument("--biotopes", default=str(paths.BIOTOPE_DIR))
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="only list files and check availability",
    )
    p.add_argument(
        "--keep-raw", action="store_true", help="keep extracted raw tiles"
    )
    p.add_argument(
        "--no-channels",
        action="store_true",
        help="skip the terrain channels (make_channels.py)",
    )
    p.add_argument(
        "--channel-data",
        default=str(paths.DATA_DIR),
        help="folder containing dgm1/, hand/, twi/",
    )
    args = p.parse_args()
    if not (args.lonlat or args.utm):
        p.error("one of --lonlat or --utm is required")
    names = [c.strip() for c in args.channels.split(",") if c.strip()]
    unknown = set(names) - {"red", "green", "blue", "nir", *channels.TERRAIN}
    if unknown or not {"red", "green", "blue"} <= set(names):
        p.error(
            f"--channels: unknown {sorted(unknown)} or red,green,blue missing"
        )
    args.variant = "rgbi" if "nir" in names else "rgb"
    terrain = [c for c in channels.TERRAIN if c in names]

    out = pathlib.Path(args.out)
    landuse_out = pathlib.Path(args.landuse_out)
    out.mkdir(parents=True, exist_ok=True)
    landuse_out.mkdir(parents=True, exist_ok=True)

    dataset = out / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    annotations.write_class_table(dataset / "classes.csv")
    done_file = dataset / "tiles.txt"
    done = (
        {
            tuple(map(int, t.split("_")[2:4]))
            for t in done_file.read_text().split()
        }
        if done_file.exists()
        else set()
    )

    bbox = (
        transform_bounds("EPSG:4326", "EPSG:25832", *args.lonlat)
        if args.lonlat
        else args.utm
    )
    tiles = list(grid.tiles_for_bbox(*bbox))
    pending = [
        (e, n) for e, n in tiles if (e, n) not in done
    ]  # any variant counts as processed
    print(
        f"DOP20: {len(tiles)} tile(s) for bbox {[round(v) for v in bbox]}, "
        f"{len(pending)} not yet processed"
    )
    if not pending:
        return

    t_start = time.time()
    if args.stage == "process":
        return process_stage(
            args, pending, out, landuse_out, dataset, done_file, terrain
        )
    # ALKIS for the full extent of the tiles, not just the requested bbox
    es, ns = zip(*pending)
    tile_extent = (
        min(es) * 1000,
        min(ns) * 1000,
        max(es) * 1000 + grid.TILE_M,
        max(ns) * 1000 + grid.TILE_M,
    )
    gemarkungen = gemarkungen_for_bbox(
        *transform_bounds("EPSG:25832", "EPSG:4326", *tile_extent)
    )
    print(
        f"ALKIS: {len(gemarkungen)} Gemarkung(en) for tile extent "
        f"{list(tile_extent)}"
    )
    # several download_data.py processes may run in parallel (neighbouring tiles
    # share
    # Gemarkungen): only one at a time downloads and converts ALKIS data
    with open(landuse_out / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for number, gname in gemarkungen:
            name = f"ALKIS-oE_08{number:04d}_{gname}_nas"
            if (landuse_out / f"{name}.gpkg").exists():
                print(f"{name}: already present, skipping")
                continue
            fetch_zip(
                f"{ALKIS_URL}/{urllib.parse.quote(name)}.zip",
                name,
                landuse_out,
                args.dry_run,
            )
        if not args.dry_run:
            for alkis_dir in sorted(
                d
                for d in landuse_out.iterdir()
                if d.is_dir() and any(d.glob("*.xml"))
            ):
                convert_alkis(alkis_dir)

    t_alkis = time.time()
    for e, n in pending:
        name = f"dop20{args.variant}_32_{e}_{n}_2_bw"
        tile_dir = fetch_zip(f"{DOP20_URL}/{name}.zip", name, out, args.dry_run)
        if args.dry_run or tile_dir is None:
            continue
        if (
            "veg" in terrain
            and not args.no_channels
            and not (tile_dir / "dom1.zip").exists()
        ):
            download(
                f"{DOM1_URL}/dom1_32_{e}_{n}_2_bw.zip", tile_dir / "dom1.zip"
            )  # for veg, kept with the raw tile
    print(
        f"TIMING download: ALKIS {t_alkis - t_start:.0f} s, DOP20 + DOM1 "
        f"{time.time() - t_alkis:.0f} s",
        flush=True,
    )
    if args.stage == "all" and not args.dry_run:
        process_stage(
            args, pending, out, landuse_out, dataset, done_file, terrain
        )


def process_stage(args, pending, out, landuse_out, dataset, done_file, terrain):
    """Makes samples and channels from downloaded raw tiles.

    Raw tiles are deleted afterwards unless --keep-raw is set.

    Args:
        args: Parsed command line.
        pending: (E, N) tiles to process.
        out: Data folder holding the raw tiles.
        landuse_out: Folder with the land use GeoPackages.
        dataset: Dataset folder.
        done_file: tiles.txt listing processed tiles.
        terrain: Terrain channels to add.
    """
    for e, n in pending:
        name = f"dop20{args.variant}_32_{e}_{n}_2_bw"
        tile_dir = out / name
        if not tile_dir.exists():
            print(f"{name}: raw tile not downloaded, skipped")
            continue
        t0 = time.time()
        samples = make_samples(
            tile_dir, landuse_out, pathlib.Path(args.biotopes), dataset
        )
        t1 = time.time()
        if not args.no_channels and terrain:
            print(f"  channels {'/'.join(terrain)}:")
            lines, _ = channels.process_tile(
                (e, n),
                [s for s in samples if not (s / "channels.json").exists()],
                args.channel_data,
                terrain,
                tile_dir / "dom1.zip",
            )
            print("\n".join(lines[1:]))
        if not args.keep_raw:
            shutil.rmtree(tile_dir)
        with open(done_file, "a") as f:
            f.write(name + "\n")
        print(
            f"TIMING process {name}: samples {t1 - t0:.0f} s, channels "
            f"{time.time() - t1:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
