r"""Selects the 2 km training tiles and their train/val/test split.

Biotope tiles are picked greedily by the rarity of their biotope area, spread
over the state (minimum spacing, maximum per 30 km region); a share of
background tiles without biotopes is added. Whole 30 km regions go to one
split, so validation and test tiles are not next to training tiles. With
--download, the tiles are downloaded and processed (download_tiles.py) with
overlapping download and processing.

Usage:
    python -m biotope_detection.data_setup.select_tiles --count 200
    python -m biotope_detection.data_setup.select_tiles --extend \
        --count 2500 --download
"""

import argparse
import pathlib
import queue
import shutil
import subprocess
import sys
import threading
import time

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from biotope_detection import annotations
from biotope_detection import grid as tile_grid
from biotope_detection import paths
from biotope_detection.data_setup import download_dgm1

REGION = 30000  # m, region size for spreading tiles and for the split
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
IGNORED_GROUPS = {
    0,
    40,
}  # "Nicht geschuetzte Biotope", "Nicht bekannt": no target for balancing


def candidate_tiles():
    """Lists all 2 km tiles completely inside Baden-Württemberg.

    Returns:
        GeoDataFrame with columns e, n and the tile geometry.
    """
    bw = download_dgm1.bw_boundary()
    tiles = list(tile_grid.tiles_for_bbox(*bw.bounds))
    grid = gpd.GeoDataFrame(
        {"e": [e for e, _ in tiles], "n": [n for _, n in tiles]},
        geometry=[
            box(
                e * 1000,
                n * 1000,
                e * 1000 + tile_grid.TILE_M,
                n * 1000 + tile_grid.TILE_M,
            )
            for e, n in tiles
        ],
        crs="EPSG:25832",
    )
    return grid[grid.within(bw)].reset_index(drop=True)


def biotope_areas(
    grid, biotope_dir, cache=paths.DATA_DIR / "biotope_areas_2km.csv"
):
    """Computes the biotope group areas per tile, cached as CSV.

    Args:
        grid: Candidate tiles (candidate_tiles).
        biotope_dir: Folder with the LUBW biotope shapefiles.
        cache: CSV cache file.

    Returns:
        DataFrame indexed like grid: area in m2 per BIOTOPTY01 code.
    """
    cache = pathlib.Path(cache)
    if cache.exists():
        c = pd.read_csv(cache)
        if (
            len(c) == len(grid)
            and (c["e"].values == grid["e"].values).all()
            and (c["n"].values == grid["n"].values).all()
        ):
            c = c.drop(columns=["e", "n"])
            c.columns = c.columns.astype(int)
            return c
    areas = _biotope_areas(grid, biotope_dir)
    areas.assign(e=grid["e"].values, n=grid["n"].values)[
        ["e", "n"] + list(areas.columns)
    ].to_csv(cache, index=False)
    return areas


def label_areas(areas):
    """Sums biotope group areas per training label.

    Args:
        areas: Output of biotope_areas.

    Returns:
        DataFrame with one column per training label; undrawn groups dropped.
    """
    cols = {}
    for g in areas.columns:
        label = int(annotations.LABEL_OF[100 + int(g)])
        if label != 0:
            cols.setdefault(label, []).append(g)
    return pd.DataFrame(
        {
            label_id: areas[gs].sum(axis=1)
            for label_id, gs in sorted(cols.items())
        },
        index=areas.index,
    )


def _biotope_areas(grid, biotope_dir):
    """Intersects all biotopes with all tiles.

    Args:
        grid: Candidate tiles.
        biotope_dir: Folder with the LUBW biotope shapefiles.

    Returns:
        DataFrame of areas in m2 per tile and BIOTOPTY01 code.
    """
    frames = [
        gpd.read_file(
            pathlib.Path(biotope_dir) / f"{layer}.shp", columns=["BIOTOPTY01"]
        ).to_crs(grid.crs)
        for layer in (
            "Offenlandkartierung_polygon",
            "Waldbiotopkartierung_polygon",
        )
    ]
    bio = pd.concat(frames, ignore_index=True)
    bio = bio[bio["BIOTOPTY01"].notna()]
    bio["geometry"] = bio.geometry.make_valid()
    bio["BIOTOPTY01"] = bio["BIOTOPTY01"].astype(int)
    parts = gpd.overlay(
        bio,
        grid.reset_index(names="tile"),
        how="intersection",
        keep_geom_type=True,
    )
    parts["area"] = parts.area
    areas = parts.pivot_table(
        index="tile",
        columns="BIOTOPTY01",
        values="area",
        aggfunc="sum",
        fill_value=0,
    )
    return areas.reindex(grid.index, fill_value=0)


def take_tile(
    i, chosen, per_region_count, allowed, xy, region_key, spacing, per_region
):
    """Adds a tile and blocks its surroundings and full regions.

    Args:
        i: Index of the tile.
        chosen: List of chosen indices, extended in place.
        per_region_count: Dict region key -> chosen tiles, updated in place.
        allowed: Boolean array of selectable tiles, updated in place.
        xy: Tile positions in m.
        region_key: Region key per tile.
        spacing: Minimum distance between tiles in m.
        per_region: Maximum tiles per region.
    """
    chosen.append(i)
    per_region_count[region_key[i]] = per_region_count.get(region_key[i], 0) + 1
    allowed[np.max(np.abs(xy - xy[i]), axis=1) < spacing] = False
    if per_region_count[region_key[i]] >= per_region:
        allowed[region_key == region_key[i]] = False


def select(
    grid,
    areas,
    count,
    n_background,
    min_spacing,
    per_region,
    existing=(),
    blocked=(),
):
    """Selects biotope and background tiles.

    Args:
        grid: Candidate tiles.
        areas: Area per tile and biotope group (or label).
        count: Total number of tiles wanted.
        n_background: Number of new background tiles.
        min_spacing: Minimum distance between tiles in km.
        per_region: Maximum tiles per 30 km region.
        existing: Indices of tiles selected earlier.
        blocked: Indices of tiles that must not be selected.

    Returns:
        Tuple (new biotope tile indices, new background tile indices).
    """
    xy = np.column_stack((grid["e"] * 1000, grid["n"] * 1000)).astype(float)
    region = (xy // REGION).astype(int)
    region_key = region[:, 0] * 10000 + region[:, 1]
    groups = [c for c in areas.columns if c not in IGNORED_GROUPS]
    a = areas[groups].to_numpy()
    share = areas.sum(axis=1).to_numpy() / tile_grid.TILE_M**2

    chosen, per_region_count = [], {}
    allowed = np.ones(len(grid), bool)
    spacing = min_spacing * 1000
    for i in blocked:
        allowed[np.max(np.abs(xy - xy[i]), axis=1) < spacing] = False
    for i in existing:
        take_tile(
            i,
            chosen,
            per_region_count,
            allowed,
            xy,
            region_key,
            spacing,
            per_region,
        )
    selected_area = (
        a[list(existing)].sum(axis=0)
        if len(existing)
        else np.zeros(len(groups))
    )
    n_old = len(chosen)
    while len(chosen) < count - n_background:
        score = (a / (selected_area + 1e4)).sum(axis=1)  # 1e4 m2 = 1 ha
        score[~allowed] = -1
        i = int(np.argmax(score))
        if score[i] <= 0:
            break
        take_tile(
            i,
            chosen,
            per_region_count,
            allowed,
            xy,
            region_key,
            spacing,
            per_region,
        )
        selected_area += a[i]
    biotope = chosen[n_old:]

    candidates = allowed & (share < 0.02)
    while len(chosen) < count and candidates.any():
        dist = np.min(
            np.abs(xy[:, None, :] - xy[chosen][None, :, :]).max(axis=2), axis=1
        )
        dist[~(candidates & allowed)] = -1
        i = int(np.argmax(dist))
        if dist[i] < 0:
            break
        take_tile(
            i,
            chosen,
            per_region_count,
            allowed,
            xy,
            region_key,
            spacing,
            per_region,
        )
    return biotope, chosen[n_old + len(biotope) :]


def region_of(sel):
    """Names the 30 km region of each tile.

    Args:
        sel: DataFrame with columns e, n.

    Returns:
        Series of region keys.
    """
    return (
        (sel["e"] * 1000 // REGION).astype(str)
        + "_"
        + (sel["n"] * 1000 // REGION).astype(str)
    )


def assign_splits(sel, groups, seed, tries=500, fixed=None):
    """Assigns whole regions to train/val/test.

    Among many random assignments, keeps the one closest to the target split
    sizes with every biotope group and background tiles in every split.

    Args:
        sel: Selected tiles.
        groups: Group columns that should appear in every split.
        seed: Random seed.
        tries: Number of random assignments.
        fixed: {region: split} of regions that keep their split.

    Returns:
        Series with the split of every tile.
    """
    fixed = fixed or {}
    region = region_of(sel)
    regions = sorted(r for r in region.unique() if r not in fixed)
    present = [
        g for g in groups if (sel[g] > 0).sum() >= 3
    ]  # groups that can be in every split
    rng = np.random.default_rng(seed)
    best, best_cost = None, np.inf
    for _ in range(tries):
        order = rng.permutation(regions)
        split, counts = dict(fixed), dict.fromkeys(SPLITS, 0)
        for r, k in fixed.items():
            counts[k] += int((region == r).sum())
        for r in order:  # fill the split that is furthest below its target
            s = min(SPLITS, key=lambda k: counts[k] / len(sel) - SPLITS[k])
            split[r] = s
            counts[s] += int((region == r).sum())
        tile_split = region.map(split)
        cost = sum(abs(counts[k] / len(sel) - SPLITS[k]) for k in SPLITS)
        cost += sum(
            1
            for s in ("val", "test")
            for g in present
            if sel.loc[tile_split == s, g].sum() == 0
        )
        background = (
            sel["kind"] == "background"
        )  # negative examples in every split, too
        cost += sum(
            abs(
                (background & (tile_split == k)).sum() / background.sum()
                - SPLITS[k]
            )
            for k in SPLITS
        )
        if cost < best_cost:
            best, best_cost = tile_split, cost
    return best


def main():
    """Selects (or extends) the tiles and optionally downloads them."""
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=200)
    p.add_argument(
        "--background",
        type=float,
        default=0.10,
        help="share of tiles with almost no biotopes",
    )
    p.add_argument(
        "--min-spacing",
        type=float,
        default=6,
        help="km between tiles (lower-left corners)",
    )
    p.add_argument(
        "--per-region", type=int, default=6, help="max. tiles per 30 km region"
    )
    p.add_argument("--seed", type=int, default=0, help="for the split")
    p.add_argument("--biotopes", default=str(paths.BIOTOPE_DIR))
    p.add_argument("--out", default=str(paths.TILES_CSV))
    p.add_argument(
        "--download",
        action="store_true",
        help="download and process the selected tiles",
    )
    p.add_argument("--min-free-gb", type=float, default=20)
    p.add_argument(
        "--parallel",
        type=int,
        default=5,
        help="tiles processed (samples, channels) at the same time",
    )
    p.add_argument(
        "--downloads",
        type=int,
        default=2,
        help="tiles downloaded at the same time",
    )
    p.add_argument(
        "--buffer",
        type=int,
        default=6,
        help="max. downloaded tiles waiting for processing",
    )
    p.add_argument(
        "--score",
        choices=["labels", "groups"],
        default="labels",
        help="rarity score over training labels or all survey groups",
    )
    p.add_argument(
        "--channels",
        default="red,green,blue,twi,veg",
        help="passed to download_data.py",
    )
    p.add_argument(
        "--extend",
        action="store_true",
        help="keep the tiles and splits in --out, add tiles up to --count",
    )
    p.add_argument(
        "--reference",
        nargs="*",
        default=["487_5480"],
        help="tiles e_n never selected (reference tiles)",
    )
    args = p.parse_args()

    out = pathlib.Path(args.out)
    if args.extend:
        old = pd.read_csv(out)
        grid = candidate_tiles()
        print(
            f"{len(grid)} tiles completely inside Baden-Wuerttemberg, "
            f"{len(old)} already selected"
        )
        areas = biotope_areas(grid, args.biotopes)
        pos = {(e, n): i for i, (e, n) in enumerate(zip(grid["e"], grid["n"]))}
        existing = [pos[(e, n)] for e, n in zip(old["e"], old["n"])]
        blocked = [
            pos[tuple(map(int, t.split("_")))]
            for t in args.reference
            if tuple(map(int, t.split("_"))) in pos
        ]
        n_new = args.count - len(old)
        score = label_areas(areas) if args.score == "labels" else areas
        biotope, background = select(
            grid,
            score,
            args.count,
            round(n_new * args.background),
            args.min_spacing,
            args.per_region,
            existing,
            blocked,
        )
        idx = biotope + background
        new = grid.loc[idx, ["e", "n"]].reset_index(drop=True)
        centres = gpd.GeoSeries(
            grid.loc[idx].geometry.centroid.values, crs=grid.crs
        ).to_crs("EPSG:4326")
        new["lon"], new["lat"] = (
            centres.x.round(5).values,
            centres.y.round(5).values,
        )
        new["kind"] = ["biotope"] * len(biotope) + ["background"] * len(
            background
        )
        new["biotope_pct"] = (
            areas.loc[idx].sum(axis=1).values / tile_grid.TILE_M**2 * 100
        ).round(1)
        groups = [f"g{c}" for c in areas.columns]
        new[groups] = (areas.loc[idx].values / 1e4).round(2)
        if "round" not in old.columns:
            old["round"] = 1
        new["round"] = int(old["round"].max()) + 1
        sel = pd.concat([old, new], ignore_index=True).fillna(
            {g: 0 for g in groups}
        )
        fixed = dict(zip(region_of(old), old["split"]))
        split = assign_splits(
            sel.drop(columns="split"),
            [g for g in groups if int(g[1:]) not in IGNORED_GROUPS],
            args.seed,
            fixed=fixed,
        )
        assert (split[: len(old)].values == old["split"].values).all()
        sel["split"] = split
        sel = sel[
            ["e", "n", "split"]
            + [c for c in sel.columns if c not in ("e", "n", "split")]
        ]
        sel.to_csv(out, index=False)
        print(
            f"saved {out}: {len(old)} old + {len(new)} new tiles ("
            + ", ".join(
                f"{k} {v}" for k, v in new["kind"].value_counts().items()
            )
            + ")"
        )
        print(
            "new tiles per split:",
            new.assign(split=split[len(old) :].values)["split"]
            .value_counts()
            .to_dict(),
            "| all:",
            sel["split"].value_counts().to_dict(),
        )
        print(
            f"regions: {region_of(sel).nunique()}, tiles per region max "
            f"{region_of(sel).value_counts().max()}"
        )
    elif out.exists():
        sel = pd.read_csv(out)
        print(
            f"using existing selection {out} ({len(sel)} tiles); delete it to "
            "select again"
        )
    else:
        grid = candidate_tiles()
        print(f"{len(grid)} tiles completely inside Baden-Wuerttemberg")
        areas = biotope_areas(grid, args.biotopes)
        biotope, background = select(
            grid,
            areas,
            args.count,
            round(args.count * args.background),
            args.min_spacing,
            args.per_region,
        )
        idx = biotope + background
        sel = grid.loc[idx, ["e", "n"]].reset_index(drop=True)
        centres = gpd.GeoSeries(
            grid.loc[idx].geometry.centroid.values, crs=grid.crs
        ).to_crs("EPSG:4326")
        sel["lon"], sel["lat"] = (
            centres.x.round(5).values,
            centres.y.round(5).values,
        )
        sel["kind"] = ["biotope"] * len(biotope) + ["background"] * len(
            background
        )
        sel["biotope_pct"] = (
            areas.loc[idx].sum(axis=1).values / tile_grid.TILE_M**2 * 100
        ).round(1)
        groups = [f"g{c}" for c in areas.columns]
        sel[groups] = (areas.loc[idx].values / 1e4).round(2)  # ha
        sel.insert(
            2,
            "split",
            assign_splits(
                sel,
                [g for g in groups if int(g[1:]) not in IGNORED_GROUPS],
                args.seed,
            ),
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        sel.to_csv(out, index=False)
        print(f"saved {out}")

        groups = [c for c in sel.columns if c.startswith("g")]
        print(
            f"\n{len(sel)} tiles: "
            + ", ".join(
                f"{k} {v}" for k, v in sel["kind"].value_counts().items()
            )
            + " | "
            + ", ".join(
                f"{k} {v}" for k, v in sel["split"].value_counts().items()
            )
        )
        print(
            f"{'group':>6} {'tiles':>6} {'ha':>8} {'statewide ha':>13}   tiles "
            "per split (train/val/test)"
        )
        for g in groups:
            c = int(g[1:])
            per_split = "/".join(
                str(int((sel.loc[sel["split"] == s, g] > 0).sum()))
                for s in SPLITS
            )
            print(
                f"{c:>6} {int((sel[g] > 0).sum()):>6} {sel[g].sum():>8.0f} "
                f"{areas[c].sum() / 1e4:>13.0f}   {per_split}"
            )

    if not args.download:
        return
    done_file = paths.DATASET_DIR / "tiles.txt"
    done = (
        {
            tuple(map(int, t.split("_")[2:4]))
            for t in done_file.read_text().split()
        }
        if done_file.exists()
        else set()
    )
    todo = [
        (k, row) for k, row in sel.iterrows() if (row.e, row.n) not in done
    ]  # any DOP20 variant counts
    print(
        f"{len(todo)} of {len(sel)} tiles to do: {args.downloads} downloading, "
        f"{args.parallel} processing, "
        f"up to {args.buffer} downloaded tiles waiting; channels "
        f"{args.channels}",
        flush=True,
    )
    TilePipeline(todo, len(sel), args).run()


def _tile_cmd(row, stage, channels):
    """Builds the download_tiles command for one tile.

    Args:
        row: Tile row with e and n.
        stage: "download" or "process".
        channels: Comma-separated channel names.

    Returns:
        Command as list.
    """
    x0, y0 = row.e * 1000, row.n * 1000
    # a bbox just inside the tile, so exactly this tile is processed
    return [
        sys.executable,
        "-m",
        "biotope_detection.data_setup.download_tiles",
        "--utm",
        str(x0 + 1),
        str(y0 + 1),
        str(x0 + tile_grid.TILE_M - 1),
        str(y0 + tile_grid.TILE_M - 1),
        "--stage",
        stage,
        "--channels",
        channels,
    ]


def _clean(text):
    """Removes progress lines from subprocess output.

    Args:
        text: Output text.

    Returns:
        Cleaned text.
    """
    return "\n".join(
        line
        for line in text.splitlines()
        if not line.lstrip().startswith(("1/", "2/", "\r"))
        and "MB  " not in line
    )


class TilePipeline:
    """Downloads and processes tiles with overlapping stages.

    Download threads fetch raw tiles while processing threads turn finished
    downloads into samples; at most --buffer raw tiles wait on disk.
    """

    def __init__(self, todo, total, args):
        """Queues the tiles.

        Args:
            todo: List of (index, tile row).
            total: Total number of selected tiles.
            args: Parsed command line.
        """
        self.todo, self.total, self.args = todo, total, args
        self.jobs = queue.Queue()
        for item in todo:
            self.jobs.put(item)
        self.ready = queue.Queue()
        self.slots = threading.Semaphore(args.buffer)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.attempts = {}
        self.stats = {
            "downloaded": 0,
            "processed": 0,
            "failed": [],
            "dl_s": 0.0,
        }
        self.t0 = time.time()

    def downloader(self):
        """Downloads queued tiles; retries failed ones later."""
        args, stats = self.args, self.stats
        while not self.stop.is_set():
            try:
                k, row = self.jobs.get_nowait()
            except queue.Empty:
                return
            free = shutil.disk_usage(".").free / 1e9
            if free < args.min_free_gb:
                print(f"stopping: only {free:.0f} GB free", flush=True)
                self.stop.set()
                return
            self.slots.acquire()
            t = time.time()
            r = subprocess.run(
                _tile_cmd(row, "download", args.channels),
                capture_output=True,
                text=True,
                cwd=paths.PROJECT_ROOT,
            )
            with self.lock:
                stats["dl_s"] += time.time() - t
                stats["downloaded"] += 1
            if r.returncode != 0:
                self.slots.release()
                tile = (row.e, row.n)
                self.attempts[tile] = self.attempts.get(tile, 0) + 1
                n_try = self.attempts[tile]
                print(
                    f"\n=== {row.e}_{row.n}: DOWNLOAD FAILED (exit "
                    f"{r.returncode}, attempt {n_try})\n"
                    f"{_clean(r.stdout + r.stderr)}",
                    flush=True,
                )
                # E.g. connection gone for a while: wait, retry the tile later.
                if n_try < 4:
                    self.jobs.put((k, row))
                    time.sleep(60 * n_try)
                else:
                    with self.lock:
                        stats["failed"].append((row.e, row.n, "download"))
                continue
            self.ready.put((k, row, time.time() - t))

    def processor(self):
        """Processes downloaded tiles until it gets None."""
        stats, n_todo = self.stats, len(self.todo)
        while True:
            item = self.ready.get()
            if item is None:
                return
            k, row, dl = item
            t = time.time()
            r = subprocess.run(
                _tile_cmd(row, "process", self.args.channels),
                capture_output=True,
                text=True,
                cwd=paths.PROJECT_ROOT,
            )
            self.slots.release()
            with self.lock:
                stats["processed"] += 1
                if r.returncode != 0:
                    stats["failed"].append((row.e, row.n, "process"))
                n = stats["processed"]
            hours = (time.time() - self.t0) / 3600
            print(
                f"\n=== tile {k + 1}/{self.total}: {row.e}_{row.n} "
                f"({row.split}, {row.kind}), exit {r.returncode} | "
                f"download {dl:.0f} s, processing {time.time() - t:.0f} s | "
                f"{n}/{n_todo} done, "
                f"{n / hours:.0f} tiles/h, ETA "
                f"{hours / n * (n_todo - n):.1f} h, waiting "
                f"{self.ready.qsize()}, "
                f"{shutil.disk_usage('.').free / 1e9:.0f} GB "
                f"free\n{_clean(r.stdout + r.stderr)}",
                flush=True,
            )

    def run(self):
        """Runs all download and processing threads until the queue is done."""
        downloaders = [
            threading.Thread(target=self.downloader)
            for _ in range(self.args.downloads)
        ]
        processors = [
            threading.Thread(target=self.processor)
            for _ in range(self.args.parallel)
        ]
        for th in downloaders + processors:
            th.start()
        for th in downloaders:
            th.join()
        for _ in processors:
            self.ready.put(None)
        for th in processors:
            th.join()
        print(
            f"\nfinished: {self.stats['processed']} tiles processed in "
            f"{(time.time() - self.t0) / 3600:.1f} h, "
            f"failed: {self.stats['failed'] or 'none'} (run again to retry; "
            "finished tiles are skipped)",
            flush=True,
        )


if __name__ == "__main__":
    main()
