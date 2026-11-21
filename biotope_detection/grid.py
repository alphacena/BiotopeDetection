"""Tile grid and georeferencing helpers.

All data uses ETRS89 / UTM zone 32N (EPSG:25832). The LGL portal serves 2 km
tiles named by their lower-left corner in km (easting odd, northing even);
each 2 km tile holds four 1 km samples.
"""

import math
import pathlib

from rasterio import transform as rio_transform

TILE_KM = 2
TILE_M = 2000


def sample_transform(pgw):
    """Reads the affine transform of a sample image from its world file.

    Args:
        pgw: Path of the world file (.pgw), which refers to pixel centres.

    Returns:
        rasterio Affine transform referring to the pixel corner.
    """
    a, d, b, e, c, f = map(float, pathlib.Path(pgw).read_text().split())
    return rio_transform.Affine(
        a, b, c - a / 2 - b / 2, d, e, f - d / 2 - e / 2
    )


def tile_of(sample):
    """Finds the 2 km tile that contains a 1 km sample.

    Args:
        sample: Sample folder, named like ``dop20rgbi_32_<E>_<N>_1_bw_<year>``.

    Returns:
        (E, N) of the tile in km.
    """
    e1, n1 = map(int, pathlib.Path(sample).name.split("_")[2:4])
    return e1 - (e1 - 1) % TILE_KM, n1 - n1 % TILE_KM


def tile_key(e_m, n_m):
    """Names the 2 km tile containing a point.

    Args:
        e_m: Easting in m.
        n_m: Northing in m.

    Returns:
        Key ``"<E>_<N>"`` of the tile (km).
    """
    e = math.floor((e_m / 1000 - 1) / 2) * 2 + 1
    n = math.floor(n_m / 1000 / 2) * 2
    return f"{e}_{n}"


def tiles_for_bbox(xmin, ymin, xmax, ymax):
    """Yields all 2 km tiles intersecting a bounding box.

    Args:
        xmin: Minimum easting in m.
        ymin: Minimum northing in m.
        xmax: Maximum easting in m.
        ymax: Maximum northing in m.

    Yields:
        (E, N) of each tile in km.
    """
    e0 = math.floor((xmin / 1000 - 1) / 2) * 2 + 1
    n0 = math.floor(ymin / 1000 / 2) * 2
    for e in range(e0, math.ceil(xmax / 1000), 2):
        for n in range(n0, math.ceil(ymax / 1000), 2):
            yield e, n


def tiles_of(geometry):
    """Finds the 2 km tiles touched by a geometry.

    Args:
        geometry: Shapely geometry in EPSG:25832.

    Returns:
        Set of tile keys ``"<E>_<N>"``.
    """
    x0, y0, x1, y1 = geometry.bounds
    return {f"{e}_{n}" for e, n in tiles_for_bbox(x0, y0, x1 + 1e-6, y1 + 1e-6)}
