"""Hand labels drawn in the viewer, stored apart from the original masks.

Files in data/manual_labels/:
    polygons.geojson: Hand-labelled polygons (EPSG:25832) with id, label,
        source, created and modified.
    locks.json: 2 km tiles marked "fully labelled"; they reject changes.
    masks/<sample>.png: Polygons rasterised per sample (255 = no label).

Training and the viewer apply the masks with apply_to_mask(); the newest
polygon wins where polygons overlap. The original mask.png is never changed.

Usage:
    python -m biotope_detection.manual_labels --rebuild
"""

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import threading
import uuid

import numpy as np
import shapely.geometry
from PIL import Image
from rasterio import features as rio_features

from biotope_detection import annotations
from biotope_detection import grid
from biotope_detection import paths

DIR = paths.DATA_DIR / "manual_labels"
POLYGONS = DIR / "polygons.geojson"
LOCKS = DIR / "locks.json"
MASKS = DIR / "masks"
NO_LABEL = 255
LOCK = threading.RLock()  # Guards polygons and locks in the viewer.


def _write(path, text):
    """Writes text atomically.

    Args:
        path: Target file.
        text: Content.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_polygons():
    """Loads all hand-labelled polygons.

    Returns:
        List of GeoJSON features.
    """
    if not POLYGONS.exists():
        return []
    return json.loads(POLYGONS.read_text(encoding="utf-8"))["features"]


def save_polygons(features):
    """Saves all hand-labelled polygons.

    Args:
        features: List of GeoJSON features.
    """
    _write(
        POLYGONS,
        json.dumps(
            {
                "type": "FeatureCollection",
                "crs": {"type": "name", "properties": {"name": "EPSG:25832"}},
                "features": features,
            },
            ensure_ascii=False,
        ),
    )


def load_locks():
    """Loads the locked tiles.

    Returns:
        Dict tile key -> lock info.
    """
    return json.loads(LOCKS.read_text()) if LOCKS.exists() else {}


def save_locks(locks):
    """Saves the locked tiles.

    Args:
        locks: Dict tile key -> lock info.
    """
    _write(LOCKS, json.dumps(locks, indent=1, sort_keys=True))


def shape_of(feature):
    """Converts a GeoJSON feature to a shapely geometry.

    Args:
        feature: GeoJSON feature.

    Returns:
        Shapely geometry.
    """
    return shapely.geometry.shape(feature["geometry"])


def new_feature(coordinates, label, source, fid=None, created=None):
    """Creates a polygon feature.

    Args:
        coordinates: GeoJSON polygon coordinates (EPSG:25832).
        label: Training label (0 = background).
        source: How it was made: drawn, prediction or truth.
        fid: Id to keep when editing; new id if None.
        created: Creation time to keep when editing.

    Returns:
        GeoJSON feature.
    """
    now = datetime.datetime.now().isoformat(timespec="seconds")
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": coordinates},
        "properties": {
            "id": fid or uuid.uuid4().hex[:12],
            "label": int(label),
            "source": source,
            "created": created or now,
            "modified": now,
        },
    }


# ---------------------------------------------------------------- rasterising


def rasterise(features, transform, shape):
    """Rasterises hand labels onto a grid.

    Args:
        features: GeoJSON features.
        transform: Affine transform of the grid.
        shape: (height, width) of the grid.

    Returns:
        uint8 array with labels and NO_LABEL elsewhere, or None if no polygon
        touches the grid. The newest polygon is drawn on top.
    """
    h, w = shape
    x0, y1 = transform.c, transform.f
    bounds = shapely.geometry.box(
        x0, y1 + transform.e * h, x0 + transform.a * w, y1
    )
    shapes = [
        (shape_of(f), f["properties"]["label"])
        for f in sorted(features, key=lambda f: f["properties"]["modified"])
    ]
    shapes = [(g, label_id) for g, label_id in shapes if g.intersects(bounds)]
    if not shapes:
        return None
    return rio_features.rasterize(
        shapes,
        out_shape=(h, w),
        transform=transform,
        fill=NO_LABEL,
        dtype="uint8",
    )


def sample_transform_and_shape(sample):
    """Reads the grid of a sample.

    Args:
        sample: Sample folder.

    Returns:
        Tuple (affine transform, (height, width)).
    """
    with Image.open(pathlib.Path(sample) / "mask.png") as im:
        w, h = im.size
    return grid.sample_transform(pathlib.Path(sample) / "rgb.pgw"), (h, w)


def update_sample_masks(samples, features=None):
    """Rewrites masks/<sample>.png for the given samples.

    Masks without any hand label are removed.

    Args:
        samples: Sample folders.
        features: GeoJSON features; loaded from disk if None.
    """
    features = load_polygons() if features is None else features
    MASKS.mkdir(parents=True, exist_ok=True)
    pal = annotations.palette(annotations.LABELS)
    pal[NO_LABEL * 3 : NO_LABEL * 3 + 3] = [0, 0, 0]
    for s in samples:
        transform, shape = sample_transform_and_shape(s)
        m = rasterise(features, transform, shape)
        out = MASKS / f"{pathlib.Path(s).name}.png"
        if m is None:
            out.unlink(missing_ok=True)
            continue
        img = Image.fromarray(m, mode="P")
        img.putpalette(pal)
        tmp = out.with_name(out.name + ".part.png")
        img.save(tmp, optimize=False, compress_level=3)
        os.replace(tmp, out)


def apply_to_mask(sample, mask):
    """Applies the hand labels of a sample to a mask.

    Args:
        sample: Sample folder.
        mask: Label mask, full or strided resolution.

    Returns:
        Mask with hand labels where present.
    """
    path = MASKS / f"{pathlib.Path(sample).name}.png"
    if not path.exists():
        return mask
    with Image.open(path) as im:
        m = np.asarray(im)
    if m.shape != mask.shape:  # e.g. a mask read at reduced resolution
        m = m[:: m.shape[0] // mask.shape[0], :: m.shape[1] // mask.shape[1]]
    return np.where(m != NO_LABEL, m, mask)


def signature(samples):
    """Hashes the hand label masks of samples, for cache invalidation.

    Args:
        samples: Sample folders.

    Returns:
        Hex digest that changes when any of their hand labels change.
    """
    h = hashlib.sha1()
    for s in samples:
        p = MASKS / f"{pathlib.Path(s).name}.png"
        if p.exists():
            h.update(f"{p.name}:{p.stat().st_mtime_ns}".encode())
    return h.hexdigest()


def main():
    """Rebuilds the per-sample hand label masks from polygons.geojson."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rebuild", action="store_true")
    p.add_argument(
        "--datasets", nargs="+", default=[str(d) for d in paths.sample_roots()]
    )
    a = p.parse_args()
    feats = load_polygons()
    print(f"{len(feats)} polygons, {len(load_locks())} locked tiles")
    if a.rebuild:
        tiles = (
            set().union(*(grid.tiles_of(shape_of(f)) for f in feats))
            if feats
            else set()
        )
        samples = []
        for d in a.datasets:
            for s in pathlib.Path(d).iterdir():
                if (s / "mask.png").exists() and (s / "rgb.pgw").exists():
                    e, n = grid.tile_of(s)
                    if (
                        f"{e}_{n}" in tiles
                        or (MASKS / f"{s.name}.png").exists()
                    ):
                        samples.append(s)
        update_sample_masks(samples, feats)
        print(f"rewrote masks of {len(samples)} samples")


if __name__ == "__main__":
    main()
