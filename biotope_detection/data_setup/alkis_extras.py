"""Extracts parcels and small water bodies from the ALKIS NAS files.

For every Gemarkung in data/Landnutzung, the NAS zip is downloaded again and
AX_Flurstueck (parcels -> data/Flurstuecke) and AX_UntergeordnetesGewaesser
(small streams, ditches, ponds -> data/Kleingewaesser) are read with an own
XML reader. Used by annotations.landuse_shapes (small waters) and orchards.py
(parcel snapping).

Usage:
    python -m biotope_detection.data_setup.alkis_extras [--downloads 3]
"""

import argparse
import concurrent.futures
import pathlib
import queue
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import geopandas as gpd
from shapely.geometry import LineString
from shapely.geometry import MultiPolygon
from shapely.geometry import Polygon
from shapely.ops import linemerge

from biotope_detection import paths

LANDUSE = paths.LANDUSE_DIR
PARCELS = paths.PARCEL_DIR
SMALL_WATERS = paths.SMALL_WATER_DIR
URL = "https://opengeodata.lgl-bw.de/data/alkis/{}.zip"
GML = "{http://www.opengis.net/gml/3.2}"


def _ring(el):
    """Reads the coordinates of a GML ring.

    Args:
        el: XML element containing posList elements.

    Returns:
        List of (x, y).
    """
    coords = []
    for pl in el.iter(GML + "posList"):
        v = list(map(float, pl.text.split()))
        pts = list(zip(v[0::2], v[1::2]))
        if coords and pts and coords[-1] == pts[0]:
            pts = pts[1:]
        coords += pts
    return coords


def _geometry(pos):
    """Converts an ALKIS position element to a shapely geometry.

    Args:
        pos: XML <position> element.

    Returns:
        Polygon(s) from surfaces, else line(s), or None.
    """
    polys = []
    for patch in pos.iter(GML + "PolygonPatch"):
        ext = next(patch.iter(GML + "exterior"), None)
        if ext is None:
            continue
        p = Polygon(
            _ring(ext), [_ring(i) for i in patch.iter(GML + "interior")]
        )
        polys.append(p if p.is_valid else p.buffer(0))
    if polys:
        return (
            polys[0]
            if len(polys) == 1
            else MultiPolygon(
                [q for p in polys for q in getattr(p, "geoms", [p])]
            )
        )
    lines = []
    for pl in pos.iter(GML + "posList"):
        v = list(map(float, pl.text.split()))
        if len(v) >= 4:
            lines.append(LineString(list(zip(v[0::2], v[1::2]))))
    if not lines:
        return None
    return lines[0] if len(lines) == 1 else linemerge(lines)


def parse(zip_path, name):
    """Writes the parcel and small water GeoPackages of one Gemarkung.

    Args:
        zip_path: Downloaded NAS zip.
        name: Gemarkung file name.

    Returns:
        Tuple (name, number of parcels, number of small waters).
    """
    parcels, waters = ([], []), ([], [])
    with zipfile.ZipFile(zip_path) as z:
        xml = next(n for n in z.namelist() if n.endswith(".xml"))
        with z.open(xml) as f:
            for _, el in ET.iterparse(f, events=("end",)):
                tag = el.tag.rsplit("}", 1)[-1]
                if tag == "AX_Flurstueck":
                    pos = next(
                        (c for c in el if c.tag.endswith("}position")), None
                    )
                    g = _geometry(pos) if pos is not None else None
                    if g is not None and not g.is_empty:
                        k = next(
                            (
                                c.text
                                for c in el
                                if c.tag.endswith("}flurstueckskennzeichen")
                            ),
                            "",
                        )
                        parcels[0].append(k)
                        parcels[1].append(g)
                    el.clear()
                elif tag == "AX_UntergeordnetesGewaesser":
                    pos = next(
                        (c for c in el if c.tag.endswith("}position")), None
                    )
                    g = _geometry(pos) if pos is not None else None
                    if g is not None and not g.is_empty:
                        fn = next(
                            (c.text for c in el if c.tag.endswith("}funktion")),
                            "",
                        )
                        waters[0].append(fn)
                        waters[1].append(g)
                    el.clear()
                elif tag.startswith("AX_") and tag not in (
                    "AX_Flurstueck",
                    "AX_UntergeordnetesGewaesser",
                ):
                    el.clear()
    for (attr, geoms), out, col in (
        (parcels, PARCELS, "kennzeichen"),
        (waters, SMALL_WATERS, "funktion"),
    ):
        out.mkdir(parents=True, exist_ok=True)
        gdf = gpd.GeoDataFrame({col: attr}, geometry=geoms, crs="EPSG:25832")
        tmp = out / f"{name}.part.gpkg"
        gdf.to_file(tmp, driver="GPKG")
        tmp.replace(out / f"{name}.gpkg")
    return name, len(parcels[0]), len(waters[0])


def download_zips(jobs, ready, failed, tmpdir):
    """Downloads queued Gemarkung zips until the queue is empty.

    Args:
        jobs: Queue of Gemarkung names to download.
        ready: Queue receiving (zip path, name) of finished downloads.
        failed: List receiving (name, error) of failed downloads.
        tmpdir: Folder for the zips.
    """
    while True:
        try:
            n = jobs.get_nowait()
        except queue.Empty:
            return
        dest = tmpdir / f"{n}.zip"
        for attempt in range(4):
            try:
                urllib.request.urlretrieve(
                    URL.format(urllib.parse.quote(n)), dest
                )
                ready.put((dest, n))
                break
            except Exception as err:  # noqa: BLE001
                if attempt == 3:
                    failed.append((n, repr(err)))
                time.sleep(30 * (attempt + 1))


def main():
    """Downloads and parses all missing Gemarkungen in parallel."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--downloads", type=int, default=3)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    names = sorted(g.stem for g in LANDUSE.glob("*.gpkg"))
    todo = [
        n
        for n in names
        if not (PARCELS / f"{n}.gpkg").exists()
        or not (SMALL_WATERS / f"{n}.gpkg").exists()
    ]
    print(f"{len(names)} Gemarkungen, {len(todo)} to do", flush=True)
    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="alkis_", dir=paths.DATA_DIR))
    jobs, ready = queue.Queue(), queue.Queue(maxsize=2 * a.workers)
    for n in todo:
        jobs.put(n)
    failed = []
    threads = [
        threading.Thread(
            target=download_zips,
            args=(jobs, ready, failed, tmpdir),
            daemon=True,
        )
        for _ in range(a.downloads)
    ]
    for t in threads:
        t.start()
    t0, done, n_parcels, n_waters = time.time(), 0, 0, 0
    with concurrent.futures.ProcessPoolExecutor(a.workers) as ex:
        pending = set()
        while (
            threads[0].is_alive()
            or any(t.is_alive() for t in threads)
            or not ready.empty()
            or pending
        ):
            while not ready.empty() and len(pending) < 2 * a.workers:
                dest, n = ready.get()
                fut = ex.submit(parse, dest, n)
                fut.dest = dest
                pending.add(fut)
            finished = [f for f in pending if f.done()]
            for f in finished:
                pending.discard(f)
                f.dest.unlink(missing_ok=True)
                try:
                    _, np_, nw = f.result()
                    n_parcels, n_waters, done = (
                        n_parcels + np_,
                        n_waters + nw,
                        done + 1,
                    )
                except Exception as err:  # noqa: BLE001
                    failed.append((f.dest.stem, repr(err)))
                if done % 100 == 0 and finished:
                    rate = done / (time.time() - t0) * 3600
                    print(
                        f"  {done}/{len(todo)} done, {rate:.0f}/h, ETA "
                        f"{(len(todo) - done) / max(rate, 1):.1f} h, "
                        f"{n_parcels} parcels, {n_waters} small waters",
                        flush=True,
                    )
            time.sleep(0.2)
    tmpdir.rmdir() if not any(tmpdir.iterdir()) else None
    print(
        f"finished: {done} Gemarkungen, {n_parcels} parcels, {n_waters} small "
        "waters "
        f"({(time.time() - t0) / 60:.0f} min); failed: {failed or 'none'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
