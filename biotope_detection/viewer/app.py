"""Browser viewer for model predictions and hand labelling.

Shows 2 km areas (reference, examples, all training tiles) with the aerial
image, terrain channels, the real mask and the prediction of any trained
model. Predictions run in a background queue and are cached on disk
(output/viewer_cache). The page offers a biotope bias, clean-up settings
(postprocess.py), per-area statistics, the expected species at a click
(species/lookup.py) and drawing of hand labels (manual_labels.py).

Usage:
    python -m biotope_detection.viewer.app [--port 8000] [--device cpu]
    then open http://localhost:8000
"""

import argparse
import collections
import concurrent.futures
import functools
import hashlib
import io
import json
import pathlib
import re
import shutil
import threading
import time

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import pyogrio
import torch
import uvicorn
from fastapi import FastAPI
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.features import shapes
from rasterio.transform import Affine
from scipy import ndimage
from shapely.geometry import Point
from shapely.geometry import box
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.validation import make_valid

from biotope_detection import annotations
from biotope_detection import grid
from biotope_detection import manual_labels as ml
from biotope_detection import model as model_lib
from biotope_detection import paths
from biotope_detection.evaluation import metrics
from biotope_detection.inference import postprocess as pp
from biotope_detection.inference import predict
from biotope_detection.species import lookup
from biotope_detection.training import dataset

STATIC = pathlib.Path(__file__).parent / "static"
LAYERS = {
    "rgb": "rgb.png",
    "nir": "nir.png",
    "dem": "dem.png",
    "hand": "hand.png",
    "twi": "twi.png",
    "veg": "veg.png",
}
LAYER_INFO = {
    "rgb": "aerial image (DOP20, true colour)",
    "nir": "near infrared",
    "dem": "terrain height (stretched per 1 km sample)",
    "hand": "height above nearest drainage",
    "twi": "topographic wetness index",
    "veg": "vegetation height (surface - terrain)",
}
TO_WGS84 = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
PIXEL_M = 0.4
TILE = 256
GAP = 300  # px between separate groups of areas
MAX_AREAS = (
    16  # per view (memory: ~0.25 GB data + ~0.5 GB model results per area)
)
BIO = np.array(annotations.BIOTOPE_LABELS)
LAND = np.array(
    [
        label_id
        for label_id in range(1, dataset.NUM_CLASSES)
        if label_id not in annotations.BIOTOPE_LABELS
    ]
)
BACKGROUND = (51, 51, 51)

app = FastAPI()
SPECIES_LOOKUP = lookup.PointLookup(
    annotations.LABELS
)  # expected species for a label at a point (species_lookup.py)
args = None
cache_lock, model_lock = threading.RLock(), threading.Lock()


class LRU(collections.OrderedDict):
    """Thread-safe least-recently-used cache."""

    def __init__(self, size):
        """Creates an empty cache.

        Args:
            size: Maximum number of entries.
        """
        super().__init__()
        self.size = size

    def get(self, key):
        """Returns a cached value (marking it recent), or None.

        Args:
            key: Cache key.
        """
        with cache_lock:
            if key in self:
                self.move_to_end(key)
                return self[key]
        return None

    def put(self, key, value):
        """Stores a value, evicting the oldest entries.

        Args:
            key: Cache key.
            value: Value.

        Returns:
            The value.
        """
        with cache_lock:
            self[key] = value
            self.move_to_end(key)
            while len(self) > self.size:
                self.popitem(last=False)
        return value


AREAS, MODELS, GEO, VIEWS = {}, {}, {}, {}
LABELS_STATE = {"features": [], "locks": {}, "version": 0}
truth_cache = LRU(
    MAX_AREAS + 2
)  # (area, labels version) -> real mask with hand labels
TREES = {}  # orchard tree points (LUBW Streuobsterhebung), loaded on first use
TREES_SHP = paths.TREES_SHP
LOADERS = concurrent.futures.ThreadPoolExecutor(
    8
)  # image decoding (releases the GIL)
area_cache, result_cache, model_cache = (
    LRU(MAX_AREAS + 2),
    LRU(4 * MAX_AREAS),
    LRU(1),
)  # results: memory-mapped
CACHE_DIR = paths.OUTPUT_DIR / "viewer_cache"
# (area, model) -> {"stamp": time computed, "bytes": size} of cached results.
DISK = {}
RESULT_KEYS = ("lu_lab", "lu_lp", "bio_lab", "bio_lp", "p_bio")
JOBS = {
    "queue": [],
    "running": None,
    "errors": {},
}  # queue: [(area, model, force)]
job_cv = threading.Condition()
# cached results of another prediction method are recomputed
PREDICT_METHOD = "mosaic-context-1"
TTA = "+tta"  # model id suffix: test-time augmentation
post_cache = LRU(
    2 * MAX_AREAS
)  # (area, model, stamp, bias, settings) -> cleaned-up label map
post_locks = {}
post_slots = threading.Semaphore(
    2
)  # clean-ups computed at the same time (memory)


def base_model(model_id):
    """Strips the test-time augmentation suffix from a model id.

    Args:
        model_id: Model id, optionally ending in TTA.
    """
    return model_id[: -len(TTA)] if model_id.endswith(TTA) else model_id


def known_model(model_id):
    """Checks whether a model id belongs to a loaded checkpoint.

    Args:
        model_id: Model id.
    """
    return base_model(model_id) in MODELS


# ---------------------------------------------------------------- catalogue


def find_areas():
    """Registers the reference, example and training tile areas."""
    ref = sorted(
        p for p in paths.REFERENCE_DIR.iterdir() if (p / "mask.png").exists()
    )
    AREAS["heddesbach"] = {
        "name": "Heddesbach (reference, not in training)",
        "group": "reference",
        "samples": ref,
    }
    tiles = pd.read_csv(paths.TILES_CSV)
    split_of = {(r.e, r.n): r.split for r in tiles.itertuples()}
    for place in sorted(paths.EXAMPLES_DIR.glob("*/dataset")):
        by_tile = {}
        for d in place.iterdir():
            if (d / "mask.png").exists() and (d / "channels.json").exists():
                by_tile.setdefault(grid.tile_of(d), []).append(d)
        for (e, n), samples in sorted(by_tile.items()):
            if len(samples) == 4:
                seen = split_of.get((e, n))
                AREAS[f"{place.parent.name}_{e}_{n}"] = {
                    "name": f"{place.parent.name} {e}_{n}"
                    + (
                        f" ({seen} tile"
                        f"{', trained' if seen == 'train' else ''})"
                        if seen
                        else ""
                    ),
                    "group": "examples",
                    "samples": sorted(samples),
                }
    by_tile = {}
    for d in paths.DATASET_DIR.iterdir():
        if (d / "mask.png").exists() and (d / "rgb.pgw").exists():
            by_tile.setdefault(grid.tile_of(d), []).append(d)
    for r in tiles.sort_values(["split", "e", "n"]).itertuples():
        samples = sorted(by_tile.get((r.e, r.n), []))
        if len(samples) == 4:
            AREAS[f"{r.split}_{r.e}_{r.n}"] = {
                "name": f"{r.e}_{r.n} ({getattr(r, 'kind', '')}, "
                f"{getattr(r, 'biotope_pct', 0):.0f} ha biotopes)",
                "group": r.split,
                "samples": samples,
            }


def find_models():
    """Registers runs/*/checkpoints/best.pt with the current label scheme."""
    for path in sorted(paths.RUNS_DIR.glob("*/checkpoints/best.pt")):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        labels = ckpt.get("labels")
        if labels is not None and len(labels) != dataset.NUM_CLASSES:
            continue  # older label scheme
        a = ckpt["args"]
        MODELS[path.parent.parent.name] = {
            "path": path,
            "channels": dataset.ordered(a.get("channels", dataset.CHANNELS)),
            "encoder": a["encoder"],
            "epoch": ckpt["epoch"],
            "best_miou": round(float(ckpt.get("best_miou", float("nan"))), 3),
            "partial_weight": a.get("partial_weight", 1.0),
            "init": a.get("init"),
        }
        del ckpt


def geo(area_id):
    """Returns position and size of an area without loading images.

    Args:
        area_id: Area id.

    Returns:
        Dict with upper-left origin (EPSG:25832), size in px at 0.4 m, layers,
        tile key and transform.
    """
    if area_id in GEO:
        return GEO[area_id]
    if area_id not in AREAS:
        raise HTTPException(404, f"unknown area {area_id}")
    samples = AREAS[area_id]["samples"]
    ts = [grid.sample_transform(s / "rgb.pgw") for s in samples]
    xs = sorted({round(t.c) for t in ts})
    ys = sorted({round(t.f) for t in ts}, reverse=True)
    w0, h0 = json.loads((samples[0] / "channels.json").read_text()).get(
        "size_px", [5000, 5000]
    )
    g = {
        "e": min(xs),
        "n": max(ys),
        "w": len(xs) * (w0 // 2),
        "h": len(ys) * (h0 // 2),
        "layers": [
            k
            for k, f in LAYERS.items()
            if all((s / f).exists() for s in samples)
        ],
    }
    g["tile"] = grid.tile_key(g["e"] + 1, g["n"] - g["h"] * PIXEL_M + 1)
    g["transform"] = Affine(PIXEL_M, 0, g["e"], 0, -PIXEL_M, g["n"])
    GEO[area_id] = g
    return g


# ---------------------------------------------------------------- data and
# model results

area_locks = {}


def area_lock(area_id):
    """Returns the lock that serialises loading of one area.

    Args:
        area_id: Area id.
    """
    with cache_lock:
        return area_locks.setdefault(area_id, threading.Lock())


def read_reduced(sample, name):
    """Reads one sample's image layer reduced to 0.4 m.

    Args:
        sample: Sample folder.
        name: Layer name (LAYERS).

    Returns:
        Array of the layer.
    """
    with Image.open(sample / LAYERS[name]) as im:
        return np.asarray(im.reduce(2))


def load_layer(samples, transforms, name):
    """Loads one image layer of an area at 0.4 m with zoom levels.

    Args:
        samples: Sample folders of the area.
        transforms: Their affine transforms.
        name: Layer name (LAYERS).

    Returns:
        List of arrays, full resolution first, each next level halved.
    """
    parts = list(
        LOADERS.map(functools.partial(read_reduced, name=name), samples)
    )
    levels = [predict.mosaic(parts, transforms)]
    while min(levels[-1].shape[:2]) > TILE:
        im = Image.fromarray(levels[-1])
        levels.append(
            np.asarray(
                im.crop((0, 0, im.width // 2 * 2, im.height // 2 * 2)).reduce(2)
            )
        )
    return levels


def area_data(area_id, layers=None):
    """Loads image layers, real mask and channel scaling of an area.

    Args:
        area_id: Area id.
        layers: Layers to load now; default all.

    Returns:
        Cached dict with layers, truth, samples, grid, scaling and transforms.
    """
    d = area_cache.get(area_id)
    if d is None:
        with area_lock(area_id):
            d = area_cache.get(area_id)
            if d is None:
                samples = AREAS[area_id]["samples"]
                transforms = [
                    grid.sample_transform(s / "rgb.pgw") for s in samples
                ]
                # label rules and orchards; hand labels: truth_of()
                masks = list(
                    LOADERS.map(
                        lambda s: dataset.read_mask(s, stride=2, hand=False),
                        samples,
                    )
                )
                xs = sorted({round(t.c) for t in transforms})
                ys = sorted({round(t.f) for t in transforms}, reverse=True)
                d = area_cache.put(
                    area_id,
                    {
                        "layers": {},
                        "truth": predict.mosaic(masks, transforms),
                        "block": masks[0].shape,
                        "samples": samples,
                        "grid": {
                            (ys.index(round(t.f)), xs.index(round(t.c))): k
                            for k, t in enumerate(transforms)
                        },
                        "scaling": [
                            json.loads((s / "channels.json").read_text()).get(
                                "scaling", {}
                            )
                            for s in samples
                        ],
                        "transforms": transforms,
                    },
                )
    have = geo(area_id)["layers"]
    for name in [label_id for label_id in (layers or have) if label_id in have]:
        if name not in d["layers"]:
            with area_lock(area_id):
                if name not in d["layers"]:
                    d["layers"][name] = load_layer(
                        d["samples"], d["transforms"], name
                    )
    return d


def truth_of(area_id):
    """Returns the real mask of an area with hand labels applied.

    Args:
        area_id: Area id.
    """
    key = (area_id, LABELS_STATE["version"])
    hit = truth_cache.get(key)
    if hit is not None:
        return hit
    d = area_data(area_id)
    g = geo(area_id)
    m = ml.rasterise(LABELS_STATE["features"], g["transform"], d["truth"].shape)
    t = d["truth"] if m is None else np.where(m != ml.NO_LABEL, m, d["truth"])
    return truth_cache.put(key, t)


def hand_label_at(area_id, x, y):
    """Returns the newest hand-labelled polygon at a pixel, or None.

    Args:
        area_id: Area id.
        x: Column in area px.
        y: Row in area px.
    """
    g = geo(area_id)
    pt = Point(g["e"] + (x + 0.5) * PIXEL_M, g["n"] - (y + 0.5) * PIXEL_M)
    hits = [f for f in LABELS_STATE["features"] if ml.shape_of(f).contains(pt)]
    return (
        max(hits, key=lambda f: f["properties"]["modified"]) if hits else None
    )


def get_model(model_id):
    """Loads a model (cached).

    Args:
        model_id: Model id.

    Returns:
        Tuple (model, mean, std, channels).
    """
    model_id = base_model(model_id)
    hit = model_cache.get(model_id)
    if hit:
        return hit
    model, mean, std, run, _ = model_lib.load_model(
        MODELS[model_id]["path"], args.device
    )
    return model_cache.put(model_id, (model, mean, std, run.channels))


def missing_channels(area_id, model_id):
    """Lists channels a model needs that an area does not have.

    Args:
        area_id: Area id.
        model_id: Model id.
    """
    have = set(geo(area_id)["layers"])
    return [
        c
        for c in MODELS[base_model(model_id)]["channels"]
        if ("rgb" if c in ("red", "green", "blue") else c) not in have
    ]


def summarise(probs):
    """Reduces class probabilities to what the viewer needs.

    Args:
        probs: Probabilities (NUM_CLASSES, h, w).

    Returns:
        Dict with the top 3 land use and top 3 biotope labels and their log
        probabilities, and the total biotope probability.
    """
    lp = probs.clamp_min(1e-12).log()
    lu_v, lu_i = lp[LAND].topk(3, dim=0)
    bi_v, bi_i = lp[BIO].topk(3, dim=0)
    return {
        "lu_lab": LAND[lu_i.numpy()].astype(np.uint8),
        "lu_lp": lu_v.half().numpy(),
        "bio_lab": BIO[bi_i.numpy()].astype(np.uint8),
        "bio_lp": bi_v.half().numpy(),
        "p_bio": probs[BIO].sum(0).half().numpy(),
    }


# ---------------------------------------------------------------- disk cache of
# model results


def ckpt_mtime(model_id):
    """Returns the modification time of a model's checkpoint.

    Args:
        model_id: Model id.
    """
    return int(MODELS[base_model(model_id)]["path"].stat().st_mtime)


def cache_path(area_id, model_id):
    """Returns the disk cache folder of a model result.

    Args:
        area_id: Area id.
        model_id: Model id.
    """
    return CACHE_DIR / model_id / area_id


def scan_cache():
    """Indexes valid cached results and removes stale or broken ones."""
    if not CACHE_DIR.exists():
        return
    for d in CACHE_DIR.glob("*/*"):
        model_id, area_id = d.parent.name, d.name
        try:
            meta = json.loads((d / "meta.json").read_text())
            ok = (
                known_model(model_id)
                and area_id in AREAS
                and meta["ckpt_mtime"] == ckpt_mtime(model_id)
                and meta.get("method") == PREDICT_METHOD
                and all((d / f"{k}.npy").exists() for k in RESULT_KEYS)
            )
        except (OSError, ValueError, KeyError):
            ok = False
        if ok:
            DISK[(area_id, model_id)] = {
                "stamp": meta["stamp"],
                "bytes": sum(f.stat().st_size for f in d.iterdir()),
            }
        elif d.name.startswith((".tmp", ".old")) or (
            known_model(model_id) and area_id in AREAS
        ):
            shutil.rmtree(
                d, ignore_errors=True
            )  # half-written, or an older best.pt or prediction method


def load_cached(area_id, model_id):
    """Opens a cached result memory-mapped.

    Args:
        area_id: Area id.
        model_id: Model id.

    Returns:
        Dict of arrays (RESULT_KEYS).
    """
    d = cache_path(area_id, model_id)
    return {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in RESULT_KEYS}


def save_cached(area_id, model_id, res, mtime):
    """Writes a result atomically, then trims the cache.

    Args:
        area_id: Area id.
        model_id: Model id.
        res: Result arrays.
        mtime: Checkpoint modification time.
    """
    d = cache_path(area_id, model_id)
    tmp = d.parent / f".tmp_{area_id}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for k in RESULT_KEYS:
        np.save(tmp / f"{k}.npy", res[k])
    stamp = time.time()
    (tmp / "meta.json").write_text(
        json.dumps(
            {
                "ckpt_mtime": mtime,
                "stamp": stamp,
                "method": PREDICT_METHOD,
                "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        )
    )
    with cache_lock:
        if d.exists():
            old = d.parent / f".old_{area_id}"
            shutil.rmtree(old, ignore_errors=True)
            d.rename(old)
            shutil.rmtree(
                old, ignore_errors=True
            )  # memory-mapped readers keep their open files
        tmp.rename(d)
        DISK[(area_id, model_id)] = {
            "stamp": stamp,
            "bytes": sum(f.stat().st_size for f in d.iterdir()),
        }
    trim_cache(keep=(area_id, model_id))


def drop_cached(area_id, model_id):
    """Removes a result from memory and disk.

    Args:
        area_id: Area id.
        model_id: Model id.
    """
    with cache_lock:
        DISK.pop((area_id, model_id), None)
        result_cache.pop((area_id, model_id), None)
        shutil.rmtree(cache_path(area_id, model_id), ignore_errors=True)


def trim_cache(keep):
    """Removes the oldest results until the cache fits --cache-gb.

    Args:
        keep: (area, model) never removed.
    """
    limit = args.cache_gb * 1e9
    while sum(v["bytes"] for v in DISK.values()) > limit:
        old = sorted((v["stamp"], k) for k, v in DISK.items() if k != keep)
        if not old:
            break
        drop_cached(*old[0][1])


def result_stamp(area_id, model_id):
    """Returns the time a cached result was computed, or None.

    Args:
        area_id: Area id.
        model_id: Model id.
    """
    hit = DISK.get((area_id, model_id))
    return hit["stamp"] if hit else None


def store_summary(res, y0, y1, probs):
    """Stores the summary of one row band (predict_mosaic callback).

    Args:
        res: Dict of result arrays, written in place.
        y0: First row of the band.
        y1: Row after the band.
        probs: Probabilities of the band.
    """
    for k, v in summarise(probs).items():
        res[k][..., y0:y1, :] = v


def result(area_id, model_id, compute=True, force=False):
    """Returns the model result of an area, computing it if needed.

    Args:
        area_id: Area id.
        model_id: Model id.
        compute: Compute if not cached.
        force: Compute again even if cached.

    Returns:
        Dict of memory-mapped arrays (summarise), or None.

    Raises:
        HTTPException: Unknown model or missing channels.
    """
    key = (area_id, model_id)
    if not force:
        hit = result_cache.get(key)
        if hit is not None:
            return hit
        if key in DISK:
            try:
                return result_cache.put(key, load_cached(area_id, model_id))
            except (OSError, ValueError):
                drop_cached(area_id, model_id)
    if not compute:
        return None
    if not known_model(model_id):
        raise HTTPException(404, f"unknown model {model_id}")
    missing = missing_channels(area_id, model_id)
    if missing:
        raise HTTPException(
            400,
            f"{AREAS[area_id]['name']} has no {', '.join(missing)} channel(s), "
            f"which model {model_id} needs",
        )
    with model_lock:
        if not force and key in DISK:
            return result(area_id, model_id, compute=False)
        mtime = ckpt_mtime(model_id)
        model, mean, std, channels = get_model(model_id)
        t = time.time()
        g = geo(area_id)
        h, w = g["h"], g["w"]
        res = {
            "lu_lab": np.zeros((3, h, w), np.uint8),
            "lu_lp": np.zeros((3, h, w), np.float16),
            "bio_lab": np.zeros((3, h, w), np.uint8),
            "bio_lp": np.zeros((3, h, w), np.float16),
            "p_bio": np.zeros((h, w), np.float16),
        }
        predict.predict_mosaic(
            model,
            AREAS[area_id]["samples"],
            mean,
            std,
            args.device,
            channels,
            functools.partial(store_summary, res),
            tta=model_id.endswith(TTA),
        )
        save_cached(area_id, model_id, res, mtime)
        res = None  # served memory-mapped from disk from now on
        with cache_lock:
            result_cache.pop(key, None)
        print(
            f"predicted {area_id} with {model_id} in {time.time() - t:.0f} s",
            flush=True,
        )
        return result(area_id, model_id, compute=False)


# ---------------------------------------------------------------- background
# prediction queue


def prediction_worker():
    """Runs queued predictions forever, recording errors per job."""
    while True:
        with job_cv:
            while not JOBS["queue"]:
                job_cv.wait()
            area_id, model_id, force = JOBS["queue"].pop(0)
            JOBS["running"] = (area_id, model_id)
        try:
            result(area_id, model_id, force=force)
            JOBS["errors"].pop((area_id, model_id), None)
        except HTTPException as e:
            JOBS["errors"][(area_id, model_id)] = e.detail
        except torch.cuda.OutOfMemoryError:
            JOBS["errors"][(area_id, model_id)] = (
                "GPU memory full (training running?): restart with --device cpu"
            )
            torch.cuda.empty_cache()
        except Exception as e:  # keep the worker alive
            JOBS["errors"][(area_id, model_id)] = f"{type(e).__name__}: {e}"
        finally:
            with job_cv:
                JOBS["running"] = None


class PredictRequest(BaseModel):
    """Body of /api/predict."""

    areas: list[str]
    model: str
    force: bool = False  # compute again although cached (only these areas)
    replace: bool = (
        True  # drop queued areas of earlier requests (another view or model)
    )


@app.post("/api/predict")
def queue_predictions(req: PredictRequest):
    """Queues predictions of areas with a model.

    Args:
        req: Areas, model, force and replace flags.

    Returns:
        Prediction status of the areas.
    """
    if not known_model(req.model):
        raise HTTPException(404, f"unknown model {req.model}")
    ids = [a for a in dict.fromkeys(req.areas) if a in AREAS]
    with job_cv:
        q = JOBS["queue"]
        if req.replace:
            q[:] = [j for j in q if j[2]]  # forced re-predictions stay
        jobs = []
        for a in ids:
            key = (a, req.model)
            if req.force:
                JOBS["errors"].pop(key, None)
            elif key in DISK or key in JOBS["errors"] or JOBS["running"] == key:
                continue
            if any(j[:2] == key for j in q):
                q[:] = [j for j in q if j[:2] != key]
            jobs.append((a, req.model, req.force))
        q[:] = jobs + q if req.force else q + jobs
        job_cv.notify()
    return prediction_status(req.model, ",".join(ids))


@app.get("/api/predict/status")
def prediction_status(model: str, areas: str):
    """Reports the prediction state of areas.

    Args:
        model: Model id.
        areas: Comma-separated area ids.

    Returns:
        Dict with the state per area and the queue length.
    """
    out = {}
    with job_cv:
        queued = {j[:2]: i for i, j in enumerate(JOBS["queue"])}
        for a in filter(None, areas.split(",")):
            key = (a, model)
            if JOBS["running"] == key:
                s = {"state": "running"}
            elif key in queued:
                s = {"state": "queued", "position": queued[key] + 1}
            elif key in JOBS["errors"]:
                s = {"state": "error", "error": JOBS["errors"][key]}
            elif key in DISK:
                s = {"state": "done"}
            else:
                s = {"state": "none"}
            s["stamp"] = result_stamp(
                a, model
            )  # an older result stays visible while computing again
            out[a] = s
        return {
            "areas": out,
            "queue": len(JOBS["queue"]) + (JOBS["running"] is not None),
        }


def predict_at(res, bias, rows=slice(None), cols=slice(None)):
    """Picks labels with biotope bias at given pixels.

    Args:
        res: Summarised result.
        bias: Biotope bias.
        rows: Row indices or slice.
        cols: Column indices or slice.

    Returns:
        Label array.
    """
    idx = np.ix_(rows, cols) if isinstance(rows, np.ndarray) else (rows, cols)
    lu = res["lu_lp"][0][idx].astype(np.float32)
    bio = res["bio_lp"][0][idx].astype(np.float32) + bias
    return np.where(bio > lu, res["bio_lab"][0][idx], res["lu_lab"][0][idx])


def post_settings(post):
    """Normalises clean-up settings from the page.

    Args:
        post: JSON settings (see postprocess.defaults).

    Returns:
        Canonical JSON string; '' = no clean-up.
    """
    if not post:
        return ""
    try:
        s = json.loads(post)
    except ValueError:
        raise HTTPException(400, "invalid clean-up settings") from None
    return json.dumps(s, sort_keys=True) if s else ""


def cleaned(area_id, model_id, bias, post):
    """Returns the cleaned-up label map of an area, cached per setting.

    Args:
        area_id: Area id.
        model_id: Model id.
        bias: Biotope bias.
        post: Canonical clean-up settings.

    Returns:
        Label map, or None if the area is not predicted.
    """
    res = result(area_id, model_id, compute=False)
    if res is None:
        return None
    key = (
        area_id,
        model_id,
        result_stamp(area_id, model_id),
        round(bias, 3),
        post,
    )
    hit = post_cache.get(key)
    if hit is not None:
        return hit
    with cache_lock:
        lock = post_locks.setdefault(key, threading.Lock())
    with lock:
        hit = post_cache.get(key)
        if hit is None:
            with post_slots:
                t = time.time()
                hit = post_cache.put(
                    key,
                    pp.postprocess(res, bias, json.loads(post), args.device),
                )
                print(
                    f"cleaned up {area_id} ({model_id}) in "
                    f"{time.time() - t:.1f} s",
                    flush=True,
                )
    with cache_lock:
        post_locks.pop(key, None)
    return hit


def predicted(
    area_id, model_id, bias, post="", rows=slice(None), cols=slice(None)
):
    """Returns the shown prediction at given pixels.

    Args:
        area_id: Area id.
        model_id: Model id.
        bias: Biotope bias.
        post: Clean-up settings ('' = raw).
        rows: Row indices or slice.
        cols: Column indices or slice.

    Returns:
        Labels, or None if the area is not predicted.
    """
    if post:
        lab = cleaned(area_id, model_id, bias, post)
        if lab is None:
            return None
        return (
            lab[np.ix_(rows, cols)]
            if isinstance(rows, np.ndarray)
            else lab[rows, cols]
        )
    res = result(area_id, model_id, compute=False)
    return None if res is None else predict_at(res, bias, rows, cols)


# ---------------------------------------------------------------- views
# (several areas)


class ViewRequest(BaseModel):
    """Body of /api/view."""

    areas: list[str]


def find_root(parent, i):
    """Returns the group root of item i (union-find with path halving).

    Args:
        parent: Parent index per item, updated in place.
        i: Item index.

    Returns:
        Index of the root.
    """
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def bounds(g):
    """Returns the bounding box of an area.

    Args:
        g: Area geometry (geo).

    Returns:
        Tuple (west, south, east, north) in m.
    """
    return (
        g["e"],
        g["n"] - g["h"] * PIXEL_M,
        g["e"] + g["w"] * PIXEL_M,
        g["n"],
    )


def layout(area_ids):
    """Places areas on one canvas.

    Touching areas keep their real relative position; separate groups are
    placed side by side.

    Args:
        area_ids: Area ids.

    Returns:
        Dict with placements, outlines, width and height in px.
    """
    gs = [geo(a) for a in area_ids]
    parent = list(range(len(gs)))
    for i in range(len(gs)):
        for j in range(i):
            a, b = bounds(gs[i]), bounds(gs[j])
            same = (
                abs(a[0] - b[0]) < 1 and abs(a[3] - b[3]) < 1
            )  # the same place twice: kept apart
            if (
                not same
                and a[0] <= b[2] + 1
                and b[0] <= a[2] + 1
                and a[1] <= b[3] + 1
                and b[1] <= a[3] + 1
            ):
                ri, rj = find_root(parent, i), find_root(parent, j)
                members = [
                    k
                    for k in range(len(gs))
                    if find_root(parent, k) in (ri, rj)
                ]
                spots = [
                    (round(gs[k]["e"]), round(gs[k]["n"])) for k in members
                ]
                if len(spots) == len(set(spots)):
                    parent[ri] = rj
    groups = {}
    for i in range(len(gs)):
        groups.setdefault(find_root(parent, i), []).append(i)
    groups = sorted(groups.values(), key=lambda m: min(m))
    boxes = []
    for m in groups:
        e0 = min(gs[i]["e"] for i in m)
        n0 = max(gs[i]["n"] for i in m)
        w = max(round((gs[i]["e"] - e0) / PIXEL_M) + gs[i]["w"] for i in m)
        h = max(round((n0 - gs[i]["n"]) / PIXEL_M) + gs[i]["h"] for i in m)
        boxes.append((m, e0, n0, w, h))
    row_width = max(
        max(b[3] for b in boxes),
        int((sum(b[3] * b[4] for b in boxes)) ** 0.5 * 1.3),
    )
    x = y = row_h = 0
    placements, outlines = [], []
    for m, e0, n0, w, h in boxes:
        if x and x + w > row_width:
            x, y, row_h = 0, y + row_h + GAP, 0
        for i in m:
            placements.append(
                {
                    "area": area_ids[i],
                    "name": AREAS[area_ids[i]]["name"],
                    "x": x + round((gs[i]["e"] - e0) / PIXEL_M),
                    "y": y + round((n0 - gs[i]["n"]) / PIXEL_M),
                    "w": gs[i]["w"],
                    "h": gs[i]["h"],
                    "layers": gs[i]["layers"],
                    "e": gs[i]["e"],
                    "n": gs[i]["n"],
                    "tile": gs[i]["tile"],
                }
            )
        outlines.append(
            {
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "e0": e0,
                "n0": n0,
                "areas": [area_ids[i] for i in m],
            }
        )
        x += w + GAP
        row_h = max(row_h, h)
    width = max(p["x"] + p["w"] for p in placements)
    height = max(p["y"] + p["h"] for p in placements)
    return {
        "placements": placements,
        "outlines": outlines,
        "width": width,
        "height": height,
    }


@app.post("/api/view")
def create_view(req: ViewRequest):
    """Creates a view of the selected areas.

    Args:
        req: Area ids.

    Returns:
        View id and layout.
    """
    ids = [a for a in dict.fromkeys(req.areas) if a in AREAS]
    if not ids:
        raise HTTPException(400, "no area selected")
    if len(ids) > MAX_AREAS:
        raise HTTPException(
            400,
            f"at most {MAX_AREAS} areas at once (memory), {len(ids)} selected",
        )
    view_id = hashlib.sha1(",".join(ids).encode()).hexdigest()[:12]
    lay = layout(ids)
    VIEWS[view_id] = lay
    return {"view": view_id, **lay}


def get_view(view_id):
    """Returns a view's layout.

    Args:
        view_id: View id.

    Raises:
        HTTPException: The view is unknown (server restarted).
    """
    if view_id not in VIEWS:
        raise HTTPException(404, "view expired, reload the page")
    return VIEWS[view_id]


@app.post("/api/load/{area_id}")
def load_area(area_id: str, layers: str = ""):
    """Loads the images and real mask of an area.

    Args:
        area_id: Area id.
        layers: Comma-separated layers; default all.

    Returns:
        Loading time and loaded layers.
    """
    t = time.time()
    d = area_data(
        area_id,
        [label_id for label_id in layers.split(",") if label_id] or None,
    )
    return {"seconds": round(time.time() - t, 1), "layers": list(d["layers"])}


@app.get("/api/area/{area_id}")
def area_info(area_id: str):
    """Describes one area for the settings panel.

    Args:
        area_id: Area id.

    Returns:
        Tile, lock, hand label statistics, cached results, missing channels.
    """
    g = geo(area_id)
    b = box(
        g["e"], g["n"] - g["h"] * PIXEL_M, g["e"] + g["w"] * PIXEL_M, g["n"]
    )
    hand = [f for f in LABELS_STATE["features"] if ml.shape_of(f).intersects(b)]
    cached = [
        {
            "model": m,
            "date": time.strftime("%Y-%m-%d %H:%M", time.localtime(v["stamp"])),
            "mb": round(v["bytes"] / 1e6),
        }
        for (a, m), v in sorted(DISK.items(), key=lambda kv: -kv[1]["stamp"])
        if a == area_id
    ]
    return {
        "area": area_id,
        "name": AREAS[area_id]["name"],
        "group": AREAS[area_id]["group"],
        "tile": g["tile"],
        "locked": LABELS_STATE["locks"].get(g["tile"]),
        "hand_polygons": len(hand),
        "hand_area_ha": round(
            sum(ml.shape_of(f).intersection(b).area for f in hand) / 1e4, 2
        ),
        "samples": [s.name for s in AREAS[area_id]["samples"]],
        "cached": cached,
        "missing_channels": {
            m: missing_channels(area_id, m)
            for m in MODELS
            if missing_channels(area_id, m)
        },
    }


class CacheRequest(BaseModel):
    """Body of /api/cache/delete."""

    area: str
    model: str


@app.post("/api/cache/delete")
def delete_cache(req: CacheRequest):
    """Deletes a cached result.

    Args:
        req: Area and model.

    Returns:
        Updated area info.
    """
    drop_cached(req.area, req.model)
    return area_info(req.area)


# ---------------------------------------------------------------- tiles


def label_palette(colors, hidden):
    """Builds the PNG palette and transparency of the label tiles.

    Args:
        colors: Colour overrides {label: "#rrggbb"}.
        hidden: Labels drawn transparent.

    Returns:
        Tuple (flat RGB palette, alpha per index).
    """
    pal = np.zeros((256, 3), np.uint8)
    for label_id, _, _, c in annotations.LABELS:
        c = colors.get(str(label_id), c)
        pal[label_id] = [int(c[i : i + 2], 16) for i in (1, 3, 5)]
    alpha = np.full(256, 255, np.uint8)
    alpha[0] = 0
    alpha[list(hidden)] = 0
    return pal.ravel().tolist(), alpha.tolist()


ERROR_PALETTE = [0, 0, 0, 40, 200, 80, 230, 40, 40] + [0] * 759
ERROR_ALPHA = [0, 255, 255] + [0] * 253


def encode(img, fmt, **kw):
    """Encodes an image as HTTP response.

    Args:
        img: PIL image.
        fmt: Image format.
        **kw: Options for PIL save.

    Returns:
        Response with caching header.
    """
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    return Response(
        buf.getvalue(),
        media_type=f"image/{fmt.lower()}",
        headers={"Cache-Control": "max-age=600"},
    )


def tile_pixels(view, z, tx, ty):
    """Maps the pixels of a map tile to the areas of a view.

    Args:
        view: View layout.
        z: Zoom level (0 = 0.4 m per px).
        tx: Tile column.
        ty: Tile row.

    Returns:
        List of (placement, out rows, out cols, area rows, area cols).
    """
    f = 2**-z
    gy = ty * TILE * f + np.arange(TILE) * f
    gx = tx * TILE * f + np.arange(TILE) * f
    out = []
    for p in view["placements"]:
        ry, rx = gy - p["y"], gx - p["x"]
        oy, ox = (
            np.nonzero((ry >= 0) & (ry < p["h"]))[0],
            np.nonzero((rx >= 0) & (rx < p["w"]))[0],
        )
        if len(oy) and len(ox):
            out.append((p, oy, ox, ry[oy], rx[ox]))
    return out


@app.get("/api/tile/{view_id}/{kind}/{z}/{tx}/{ty}")
def tile(
    view_id: str,
    kind: str,
    z: int,
    tx: int,
    ty: int,
    model: str = "",
    bias: float = 0.0,
    layer: str = "rgb",
    cmap: str = "gray",
    colors: str = "{}",
    hidden: str = "",
    post: str = "",
):
    """Renders one 256 px map tile.

    Args:
        view_id: View id.
        kind: base (layer, JPEG), prediction, truth or errors (PNG).
        z: Zoom level.
        tx: Tile column.
        ty: Tile row.
        model: Model id.
        bias: Biotope bias.
        layer: Base layer.
        cmap: Colour map of terrain layers.
        colors: JSON colour overrides.
        hidden: Comma-separated hidden labels.
        post: Clean-up settings.

    Returns:
        Image response.
    """
    view = get_view(view_id)
    z = min(z, 0)
    k = -z
    parts = tile_pixels(view, z, tx, ty)
    if kind == "base":
        out = np.zeros((TILE, TILE, 3), np.uint8)
        out[:] = BACKGROUND
        for p, oy, ox, ry, rx in parts:
            d = area_cache.get(p["area"])
            if d is None or layer not in d["layers"]:
                continue
            levels = d["layers"][layer]
            lev = min(k, len(levels) - 1)
            a = levels[lev]
            s = 2**lev
            v = a[
                np.ix_(
                    np.minimum(ry // s, a.shape[0] - 1),
                    np.minimum(rx // s, a.shape[1] - 1),
                )
            ]
            if v.ndim == 2:
                v = (
                    (matplotlib.colormaps[cmap](v)[..., :3] * 255).astype(
                        np.uint8
                    )
                    if cmap != "gray"
                    else np.repeat(v[..., None], 3, axis=2)
                )
            out[np.ix_(oy, ox)] = v
        return encode(Image.fromarray(out), "JPEG", quality=88)
    hidden_set = {int(h) for h in hidden.split(",") if h}
    post = post_settings(post)
    out = np.zeros((TILE, TILE), np.uint8)
    for p, oy, ox, ry, rx in parts:
        d = area_cache.get(p["area"])
        if d is None:
            continue
        if kind == "parcels":
            pb = parcels_of(p["area"])
            if pb is not None:
                f = 2**-z
                if f == 1:
                    out[np.ix_(oy, ox)] = pb[np.ix_(ry, rx)]
                # zoomed out: a line pixel if any pixel of the f x f block is a
                # line
                else:
                    blk = (
                        pb[: pb.shape[0] // f * f, : pb.shape[1] // f * f]
                        .reshape(pb.shape[0] // f, f, pb.shape[1] // f, f)
                        .max((1, 3))
                    )
                    out[np.ix_(oy, ox)] = blk[
                        np.ix_(
                            np.minimum(ry // f, blk.shape[0] - 1),
                            np.minimum(rx // f, blk.shape[1] - 1),
                        )
                    ]
            continue
        if kind == "trees":
            pts = trees_of(p["area"])
            if pts is not None and len(pts):
                f = 2**-z
                py, px = (pts[:, 1] - ry[0]) / f, (pts[:, 0] - rx[0]) / f
                ok = (
                    (py >= -2)
                    & (py < len(ry) + 2)
                    & (px >= -2)
                    & (px < len(rx) + 2)
                )
                r = 2 if z >= -1 else 1
                for yy, xx in zip(
                    py[ok].astype(int) + oy[0], px[ok].astype(int) + ox[0]
                ):
                    out[
                        max(yy - r, 0) : max(yy + r + 1, 0),
                        max(xx - r, 0) : max(xx + r + 1, 0),
                    ] = 1
            continue
        truth = truth_of(p["area"])[np.ix_(ry, rx)]
        if kind == "truth":
            out[np.ix_(oy, ox)] = truth
            continue
        pred = (
            predicted(p["area"], model, bias, post, ry, rx) if model else None
        )
        if pred is None:
            continue
        if kind == "prediction":
            out[np.ix_(oy, ox)] = pred
        elif (
            kind == "errors"
        ):  # 1 correct, 2 wrong, 0 not scored or both labels hidden
            e = np.where(truth == pred, 1, 2).astype(np.uint8)
            e[truth == 0] = 0
            if hidden_set:
                e[
                    np.isin(truth, list(hidden_set))
                    & np.isin(pred, list(hidden_set))
                ] = 0
            out[np.ix_(oy, ox)] = e
    img = Image.fromarray(out, mode="P")
    if kind == "parcels":
        img.putpalette([0, 0, 0, 255, 255, 255] + [0] * 762)
        return encode(
            img,
            "PNG",
            transparency=bytes([0, 200] + [0] * 254),
            compress_level=1,
        )
    if kind == "trees":
        img.putpalette([0, 0, 0, 255, 230, 0] + [0] * 762)
        return encode(
            img,
            "PNG",
            transparency=bytes([0, 255] + [0] * 254),
            compress_level=1,
        )
    if kind == "errors":
        img.putpalette(ERROR_PALETTE)
        return encode(
            img, "PNG", transparency=bytes(ERROR_ALPHA), compress_level=1
        )
    pal, alpha = label_palette(json.loads(colors), hidden_set)
    img.putpalette(pal)
    return encode(img, "PNG", transparency=bytes(alpha), compress_level=1)


# ---------------------------------------------------------------- statistics
# and click information


@app.get("/api/view/{view_id}/stats")
def stats(
    view_id: str,
    model: str = "",
    bias: float = 0.0,
    area: str = "",
    post: str = "",
):
    """Computes accuracy and IoU of the shown prediction.

    Args:
        view_id: View id.
        model: Model id.
        bias: Biotope bias.
        area: One area id; default all areas of the view.
        post: Clean-up settings.

    Returns:
        Metrics, or the areas still missing a prediction.
    """
    view = get_view(view_id)
    post = post_settings(post)
    conf = np.zeros((dataset.NUM_CLASSES, dataset.NUM_CLASSES), np.int64)
    bio_pred = bio_true = n = 0
    missing = []
    if not model:
        return {"missing": [], "no_model": True}
    for p in view["placements"]:
        if area and p["area"] != area:
            continue
        d = area_cache.get(p["area"])
        pred = (
            predicted(p["area"], model, bias, post) if d is not None else None
        )
        if pred is None:
            missing.append(p["area"])
            continue
        truth = truth_of(p["area"])
        valid = truth > 0
        conf += np.bincount(
            truth[valid].astype(np.int64) * dataset.NUM_CLASSES + pred[valid],
            minlength=dataset.NUM_CLASSES**2,
        ).reshape(dataset.NUM_CLASSES, dataset.NUM_CLASSES)
        bio_pred += np.isin(pred, BIO).sum()
        bio_true += np.isin(truth, BIO).sum()
        n += truth.size
    if not n:
        return {"missing": missing}
    m = metrics.metrics_from_confusion(conf)
    pc = m["per_class"]
    return {
        "pixel_acc": m["pixel_acc"],
        "miou": metrics.finite_or_none(m["miou"]),
        "miou_biotope": metrics.finite_or_none(m["miou_biotope"]),
        "miou_landuse": metrics.finite_or_none(m["miou_landuse"]),
        "biotope_area_pred": bio_pred / n,
        "biotope_area_truth": bio_true / n,
        "missing": missing,
        "per_label": {
            str(label_id): {
                "iou": metrics.finite_or_none(pc["iou"][label_id]),
                "pixels": int(conf[label_id].sum()),
                "predicted": int(conf[:, label_id].sum()),
            }
            for label_id in range(1, dataset.NUM_CLASSES)
        },
    }


@app.get("/api/view/{view_id}/pixel")
def pixel(
    view_id: str,
    x: int,
    y: int,
    model: str = "",
    bias: float = 0.0,
    post: str = "",
):
    """Describes a clicked pixel.

    Args:
        view_id: View id.
        x: Column in view px.
        y: Row in view px.
        model: Model id.
        bias: Biotope bias.
        post: Clean-up settings.

    Returns:
        Coordinates, real and hand label, top 3 labels and channel values.
    """
    view = get_view(view_id)
    hit = [
        p
        for p in view["placements"]
        if p["x"] <= x < p["x"] + p["w"] and p["y"] <= y < p["y"] + p["h"]
    ]
    if not hit:
        raise HTTPException(400, "no area here")
    p = hit[0]
    ax, ay = x - p["x"], y - p["y"]
    d = area_data(p["area"], ["rgb"])  # other layers: values only once loaded
    g = geo(p["area"])
    e = g["e"] + (ax + 0.5) * PIXEL_M
    n = g["n"] - (ay + 0.5) * PIXEL_M
    lon, lat = TO_WGS84.transform(e, n)
    bh, bw = d["block"]
    k = d["grid"][(ay // bh, ax // bw)]
    t = int(truth_of(p["area"])[ay, ax])
    t0 = int(d["truth"][ay, ax])
    hand = hand_label_at(p["area"], ax, ay)
    out = {
        "area": p["area"],
        "area_name": p["name"],
        "x": ax,
        "y": ay,
        "utm_e": round(e, 1),
        "utm_n": round(n, 1),
        "lon": round(lon, 6),
        "lat": round(lat, 6),
        "sample": d["samples"][k].name,
        "sample_x": 2 * (ax % bw),
        "sample_y": 2 * (ay % bh),
        "truth": {"id": t, "name": annotations.LABELS[t][1]},
        "original": {"id": t0, "name": annotations.LABELS[t0][1]},
        "hand": hand["properties"] if hand else None,
        "tile": p["tile"],
        "locked": p["tile"] in LABELS_STATE["locks"],
    }
    values = {}
    for name, levels in list(d["layers"].items()):
        v = levels[0][ay, ax]
        if name == "rgb":
            values["rgb"] = [int(c) for c in v]
            continue
        sc = d["scaling"][k].get(name)
        values[name] = (
            (
                round(sc["min"] + int(v) / 255 * (sc["max"] - sc["min"]), 2),
                sc.get("unit", ""),
            )
            if sc
            else (int(v), "0-255")
        )
    out["values"] = values
    res = result(p["area"], model, compute=False) if model else None
    if res is not None:
        # exact probabilities with bias b: biotope p * e^b / Z, land use p / Z,
        # Z = 1 - P_bio + e^b P_bio
        p_bio = float(res["p_bio"][ay, ax])
        z = 1 - p_bio + np.exp(bias) * p_bio
        cand = [
            (
                int(res["lu_lab"][i, ay, ax]),
                float(np.exp(res["lu_lp"][i, ay, ax])),
                False,
            )
            for i in range(3)
        ] + [
            (
                int(res["bio_lab"][i, ay, ax]),
                float(np.exp(res["bio_lp"][i, ay, ax])),
                True,
            )
            for i in range(3)
        ]
        cand = [
            (label_id, (pr * np.exp(bias) if bio else pr) / z, pr)
            for label_id, pr, bio in cand
        ]
        cand.sort(key=lambda c: -c[1])
        out["top3"] = [
            {
                "id": label_id,
                "name": annotations.LABELS[label_id][1],
                "prob": pb,
                "prob_no_bias": pr,
            }
            for label_id, pb, pr in cand[:3]
        ]
        out["biotope_total"] = {
            "prob": np.exp(bias) * p_bio / z,
            "prob_no_bias": p_bio,
        }
        post = post_settings(post)
        if post:
            shown = int(
                predicted(
                    p["area"], model, bias, post, np.array([ay]), np.array([ax])
                )[0, 0]
            )
            out["shown"] = {"id": shown, "name": annotations.LABELS[shown][1]}
    return out


@app.get("/api/view/{view_id}/species")
def species(
    view_id: str,
    x: int,
    y: int,
    model: str = "",
    bias: float = 0.0,
    post: str = "",
    source: str = "auto",
):
    """Returns the expected plants and animals at a click.

    Args:
        view_id: View id.
        x: Column in view px.
        y: Row in view px.
        model: Model id.
        bias: Biotope bias.
        post: Clean-up settings.
        source: Label source: auto, prediction or truth.

    Returns:
        Species lookup result (species/lookup.py).
    """
    p = pixel(view_id, x, y, model, bias, post)
    if source == "truth" or not p.get("top3"):
        label, src = p["truth"]["id"], "real mask"
    else:
        label, src = (
            (p["shown"]["id"], "prediction (cleaned up)")
            if p.get("shown")
            else (p["top3"][0]["id"], "prediction")
        )
    out = SPECIES_LOOKUP.at(p["utm_e"], p["utm_n"], label)
    out["source"] = src
    return out


# ---------------------------------------------------------------- orchard trees


def trees_of(area_id):
    """Returns the orchard tree points of an area in area px, or None.

    Args:
        area_id: Area id.
    """
    if area_id in TREES:
        return TREES[area_id]
    if not TREES_SHP.exists():
        return None
    g = geo(area_id)
    e1, n0 = g["e"] + g["w"] * PIXEL_M, g["n"] - g["h"] * PIXEL_M
    df = pyogrio.read_dataframe(
        TREES_SHP, bbox=(g["e"], n0, e1, g["n"]), columns=[]
    )
    pts = (
        np.stack(
            [
                (df.geometry.x - g["e"]) / PIXEL_M,
                (g["n"] - df.geometry.y) / PIXEL_M,
            ],
            1,
        )
        if len(df)
        else np.zeros((0, 2))
    )
    TREES[area_id] = pts
    return pts


PARCEL_LINES = LRU(MAX_AREAS + 2)


def parcels_of(area_id):
    """Rasterises the parcel boundaries of an area (1 = line), or None.

    Args:
        area_id: Area id.
    """
    hit = PARCEL_LINES.get(area_id)
    if hit is not None:
        return hit
    folder = paths.PARCEL_DIR
    if not folder.exists():
        return None
    g = geo(area_id)
    b = (g["e"], g["n"] - g["h"] * PIXEL_M, g["e"] + g["w"] * PIXEL_M, g["n"])
    frames = [gpd.read_file(f, bbox=b) for f in annotations.gpkgs_in(folder, b)]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return PARCEL_LINES.put(area_id, np.zeros((g["h"], g["w"]), np.uint8))
    lines = pd.concat(frames, ignore_index=True).geometry.boundary
    r = rasterize(
        [
            (label_id, 1)
            for label_id in lines
            if label_id is not None and not label_id.is_empty
        ],
        out_shape=(g["h"], g["w"]),
        transform=g["transform"],
        fill=0,
        dtype="uint8",
    )
    return PARCEL_LINES.put(area_id, r)


# ---------------------------------------------------------------- hand labels


class SaveRequest(BaseModel):
    """Body of /api/labels/save."""

    id: str | None = None
    label: int
    source: str = "drawn"
    coordinates: list  # GeoJSON polygon rings in EPSG:25832


class IdRequest(BaseModel):
    """Body of /api/labels/delete."""

    id: str


class LockRequest(BaseModel):
    """Body of /api/locks."""

    tile: str
    locked: bool


def samples_touching(geoms):
    """Lists the samples in the 2 km tiles touched by geometries.

    Args:
        geoms: Shapely geometries.
    """
    tiles = set().union(*(grid.tiles_of(g) for g in geoms)) if geoms else set()
    out = []
    for a in AREAS.values():
        for s in a["samples"]:
            e, n = grid.tile_of(s)
            if f"{e}_{n}" in tiles:
                out.append(s)
    return out


def check_unlocked(geom):
    """Rejects changes in locked tiles.

    Args:
        geom: Shapely geometry.

    Raises:
        HTTPException: A touched tile is locked.
    """
    locked = sorted(grid.tiles_of(geom) & set(LABELS_STATE["locks"]))
    if locked:
        raise HTTPException(
            423,
            f"tile {', '.join(locked)} is marked fully labelled (locked): "
            "unlock it first",
        )


def labels_changed(geoms):
    """Saves the polygons and rebuilds the affected hand label masks.

    Args:
        geoms: Geometries whose tiles changed.
    """
    ml.save_polygons(LABELS_STATE["features"])
    LABELS_STATE["version"] += 1
    ml.update_sample_masks(samples_touching(geoms), LABELS_STATE["features"])


@app.get("/api/labels")
def get_labels():
    """Returns all hand-labelled polygons, locks and the labels version."""
    return {
        "features": LABELS_STATE["features"],
        "locks": LABELS_STATE["locks"],
        "version": LABELS_STATE["version"],
    }


@app.post("/api/labels/save")
def save_label(req: SaveRequest):
    """Creates or updates a hand-labelled polygon.

    Args:
        req: Coordinates, label, source and optional id.

    Returns:
        The saved GeoJSON feature.
    """
    if not 0 <= req.label < dataset.NUM_CLASSES:
        raise HTTPException(400, f"unknown label {req.label}")
    geom = shape({"type": "Polygon", "coordinates": req.coordinates})
    if not geom.is_valid:
        geom = make_valid(geom)
        if (
            geom.geom_type != "Polygon"
        ):  # e.g. a self-crossing outline: keep the largest part
            parts = [
                g
                for g in getattr(geom, "geoms", [geom])
                if g.geom_type == "Polygon"
            ]
            if not parts:
                raise HTTPException(400, "invalid polygon")
            geom = max(parts, key=lambda g: g.area)
    if geom.area < 0.5:
        raise HTTPException(400, "polygon too small")
    with ml.LOCK:
        feats = LABELS_STATE["features"]
        old = (
            next((f for f in feats if f["properties"]["id"] == req.id), None)
            if req.id
            else None
        )
        check_unlocked(geom)
        if old:
            check_unlocked(ml.shape_of(old))
        coords = [list(map(list, geom.exterior.coords))] + [
            list(map(list, r.coords)) for r in geom.interiors
        ]
        f = ml.new_feature(
            coords,
            req.label,
            old["properties"]["source"] if old else req.source,
            fid=req.id if old else None,
            created=old["properties"]["created"] if old else None,
        )
        if old:
            feats.remove(old)
        feats.append(f)
        labels_changed([geom] + ([ml.shape_of(old)] if old else []))
    return f


@app.post("/api/labels/delete")
def delete_label(req: IdRequest):
    """Deletes a hand-labelled polygon.

    Args:
        req: Polygon id.

    Returns:
        Id of the deleted polygon.
    """
    with ml.LOCK:
        feats = LABELS_STATE["features"]
        old = next((f for f in feats if f["properties"]["id"] == req.id), None)
        if not old:
            raise HTTPException(404, "polygon not found")
        check_unlocked(ml.shape_of(old))
        feats.remove(old)
        labels_changed([ml.shape_of(old)])
    return {"deleted": req.id}


@app.post("/api/locks")
def set_lock(req: LockRequest):
    """Locks or unlocks a 2 km tile.

    Args:
        req: Tile key and lock flag.

    Returns:
        All locks.
    """
    with ml.LOCK:
        locks = LABELS_STATE["locks"]
        if req.locked:
            locks[req.tile] = {"date": time.strftime("%Y-%m-%dT%H:%M:%S")}
        else:
            locks.pop(req.tile, None)
        ml.save_locks(locks)
    return {"locks": locks}


@app.get("/api/view/{view_id}/region")
def region(
    view_id: str,
    x: int,
    y: int,
    source: str = "prediction",
    model: str = "",
    bias: float = 0.0,
    post: str = "",
):
    """Returns the connected region at a pixel as polygon.

    Args:
        view_id: View id.
        x: Column in view px.
        y: Row in view px.
        source: prediction or truth.
        model: Model id.
        bias: Biotope bias.
        post: Clean-up settings.

    Returns:
        Label, name, polygon coordinates and area of the region.
    """
    view = get_view(view_id)
    hit = [
        p
        for p in view["placements"]
        if p["x"] <= x < p["x"] + p["w"] and p["y"] <= y < p["y"] + p["h"]
    ]
    if not hit:
        raise HTTPException(400, "no area here")
    p = hit[0]
    ax, ay = x - p["x"], y - p["y"]
    if source == "truth":
        m = truth_of(p["area"])
    else:
        m = (
            predicted(p["area"], model, bias, post_settings(post))
            if model
            else None
        )
        if m is None:
            raise HTTPException(400, "model not computed for this area")
    label = int(m[ay, ax])
    comp, _ = ndimage.label(m == label)
    sel = comp == comp[ay, ax]
    ys, xs = np.nonzero(sel)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    g = geo(p["area"])
    tr = Affine(
        PIXEL_M, 0, g["e"] + x0 * PIXEL_M, 0, -PIXEL_M, g["n"] - y0 * PIXEL_M
    )
    sub = sel[y0:y1, x0:x1].astype(np.uint8)
    geom = unary_union(
        [
            shape(s)
            for s, v in shapes(sub, mask=sub.astype(bool), transform=tr)
            if v == 1
        ]
    )
    if geom.geom_type != "Polygon":
        geom = max(geom.geoms, key=lambda q: q.area)
    for tol in (0.5, 1.0, 2.0, 4.0, 8.0):
        simple = geom.simplify(tol, preserve_topology=True)
        if (
            len(simple.exterior.coords)
            + sum(len(r.coords) for r in simple.interiors)
            <= 600
        ):
            break
    coords = [list(map(list, simple.exterior.coords))] + [
        list(map(list, r.coords)) for r in simple.interiors
    ]
    return {
        "label": label,
        "name": annotations.LABELS[label][1],
        "coordinates": coords,
        "area_m2": round(geom.area),
        "source": source,
        "tile": p["tile"],
    }


# ---------------------------------------------------------------- page and
# start


@app.get("/")
def index():
    # version the own scripts and styles, so the browser never keeps an old
    # app.js after a change
    """Serves the page with versioned script and style URLs."""
    html = (STATIC / "index.html").read_text()
    for f in ("app.js", "style.css"):
        html = html.replace(
            f"/static/{f}", f"/static/{f}?v={int((STATIC / f).stat().st_mtime)}"
        )
    return Response(
        html, media_type="text/html", headers={"Cache-Control": "no-store"}
    )


def area_tile(area_id):
    """Returns the 2 km tile key of an area.

    Args:
        area_id: Area id.
    """
    m = re.search(r"_(\d+)_(\d+)$", area_id)
    return f"{m[1]}_{m[2]}" if m else geo(area_id)["tile"]


@app.get("/api/config")
def config():
    """Returns areas, models, labels and defaults for the page."""
    return {
        "areas": [
            {
                "id": k,
                "name": v["name"],
                "group": v["group"],
                "tile": area_tile(k),
            }
            for k, v in AREAS.items()
        ],
        "models": [
            {
                "id": k,
                **{
                    f: v[f]
                    for f in (
                        "channels",
                        "encoder",
                        "epoch",
                        "best_miou",
                        "partial_weight",
                        "init",
                    )
                },
            }
            for k, v in MODELS.items()
        ],
        "labels": [
            {
                "id": label_id,
                "name": n,
                "color": c,
                "biotope": label_id in annotations.BIOTOPE_LABELS,
            }
            for label_id, n, _, c in annotations.LABELS
        ],
        "layer_info": LAYER_INFO,
        "pixel_m": PIXEL_M,
        "post_defaults": pp.defaults(),
        "max_areas": MAX_AREAS,
        "trees": TREES_SHP.exists(),
        "default_model": "20261105_194022_rgb_twi_veg"
        if "20261105_194022_rgb_twi_veg" in MODELS
        else None,
    }


@app.exception_handler(torch.cuda.OutOfMemoryError)
def oom(_, err):
    """Answers GPU out-of-memory errors with HTTP 507.

    Args:
        _: Request.
        err: The error.
    """
    return JSONResponse(
        {
            "detail": "GPU memory full (training running?): "
            "restart with --device cpu"
        },
        507,
    )


def main():
    """Starts the viewer server."""
    global args
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--host",
        default="127.0.0.1",
        help="0.0.0.0 to open it from other computers in the network",
    )
    p.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument(
        "--cache-gb",
        type=float,
        default=40,
        help="disk space for cached model results",
    )
    args = p.parse_args()
    find_areas()
    find_models()
    scan_cache()
    print(
        f"{len(DISK)} cached model results "
        f"({sum(v['bytes'] for v in DISK.values()) / 1e9:.1f} GB)"
    )
    threading.Thread(target=prediction_worker, daemon=True).start()
    threading.Thread(
        target=SPECIES_LOOKUP.load, daemon=True
    ).start()  # species tables, ~30 s
    LABELS_STATE["features"], LABELS_STATE["locks"] = (
        ml.load_polygons(),
        ml.load_locks(),
    )
    print(
        f"{len(LABELS_STATE['features'])} hand-labelled polygons, "
        f"{len(LABELS_STATE['locks'])} locked tiles"
    )
    print(f"{len(AREAS)} areas, {len(MODELS)} models: {', '.join(MODELS)}")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    print(f"open http://localhost:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
