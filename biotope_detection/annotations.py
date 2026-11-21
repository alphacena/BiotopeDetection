"""Class table, training labels and mask construction from ALKIS and LUBW data.

Source ids (CLASSES): 0 = background, 1..99 = ALKIS land use, 100 + BIOTOPTY01
= LUBW biotope group. Training labels (LABELS) merge the source ids into 22
labels; label 0 is ignored in training. Per pixel, a mapped biotope wins over
a land use border zone (label 0), which wins over the land use.
"""

import csv
import json
import pathlib

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio

from biotope_detection import paths

LAYERS = {
    "Offenlandkartierung_polygon": "-",
    "Waldbiotopkartierung_polygon": "--",
}

# ALKIS land use layers -> label; for Landwirtschaft/Wald split by
# vegetationsmerkmal code
LANDUSE_LAYERS = {
    "AX_Landwirtschaft": {
        "1010": "Ackerland",
        "1011": "Streuobstacker",
        "1020": "Grünland",
        "1021": "Streuobstwiese",
        "1030": "Gartenland",
        "1040": "Weingarten",
        "1050": "Obstplantage",
        "1200": "Brachland",
        None: "Landwirtschaft",
    },
    "AX_Wald": {
        "1100": "Laubwald",
        "1200": "Nadelwald",
        "1300": "Mischwald",
        None: "Wald",
    },
    "AX_Gehoelz": "Gehölz",
    "AX_Heide": "Heide",
    "AX_Moor": "Moor",
    "AX_Sumpf": "Sumpf",
    "AX_UnlandVegetationsloseFlaeche": "Unland",
    "AX_Fliessgewaesser": "Gewässer",
    "AX_StehendesGewaesser": "Gewässer",
    "AX_Wohnbauflaeche": "Siedlung",
    "AX_FlaecheGemischterNutzung": "Siedlung",
    "AX_FlaecheBesondererFunktionalerPraegung": "Siedlung",
    "AX_IndustrieUndGewerbeflaeche": "Industrie/Gewerbe",
    "AX_TagebauGrubeSteinbruch": "Industrie/Gewerbe",
    "AX_SportFreizeitUndErholungsflaeche": "Sport/Freizeit",
    "AX_Friedhof": "Sport/Freizeit",
    "AX_Strassenverkehr": "Verkehr",
    "AX_Weg": "Verkehr",
    "AX_Platz": "Verkehr",
    "AX_Bahnverkehr": "Verkehr",
}

# (id, group, name, color)
CLASSES = [
    (
        0,
        "none",
        "Hintergrund: keine Daten oder Randzone (im Training ignoriert)",
        "#000000",
    ),
    (1, "landuse", "Ackerland", "#f0d050"),
    (2, "landuse", "Grünland", "#a8e070"),
    (3, "landuse", "Streuobstwiese", "#d0f080"),
    (4, "landuse", "Streuobstacker", "#e0e080"),
    (5, "landuse", "Gartenland", "#e0a0d0"),
    (6, "landuse", "Weingarten", "#b06090"),
    (7, "landuse", "Obstplantage", "#c0d040"),
    (8, "landuse", "Brachland", "#d8c8a0"),
    (9, "landuse", "Landwirtschaft", "#e8e0a0"),
    (10, "landuse", "Laubwald", "#40b060"),
    (11, "landuse", "Nadelwald", "#105030"),
    (12, "landuse", "Mischwald", "#208048"),
    (13, "landuse", "Wald", "#307040"),
    (14, "landuse", "Gehölz", "#70c0a0"),
    (15, "landuse", "Heide", "#c090c0"),
    (16, "landuse", "Moor", "#806040"),
    (17, "landuse", "Sumpf", "#60a0a0"),
    (18, "landuse", "Unland", "#c8b8a0"),
    (19, "landuse", "Gewässer", "#3080e0"),
    (20, "landuse", "Siedlung", "#e05040"),
    (21, "landuse", "Industrie/Gewerbe", "#9060c0"),
    (22, "landuse", "Sport/Freizeit", "#ff90c0"),
    (23, "landuse", "Verkehr", "#c0c0c0"),
    (
        24,
        "landuse",
        "Kleingewässer",
        "#5090e0",
    ),  # ALKIS AX_UntergeordnetesGewaesser (alkis_extras.py), open land only
    (100, "biotope", "Nicht geschützte Biotope", "#808080"),
    (
        110,
        "biotope",
        "Moore, Sümpfe, Röhrichtbestände, Riede, Gewässervegetation",
        "#8c564b",
    ),
    (111, "biotope", "Naturnahe Bruch-, Sumpf-, Auwälder", "#17becf"),
    (
        112,
        "biotope",
        "Streuwiesen, seggen- und binsenreiche Nasswiesen",
        "#9edae5",
    ),
    (
        113,
        "biotope",
        "Quellbereiche, natürliche und naturnahe Bereiche fließender "
        "Binnengewässer "
        "einschließlich ihrer Ufer, regelmäßig überschwemmte Bereiche",
        "#1f77b4",
    ),
    (
        114,
        "biotope",
        "Altarme, natürliche und naturnahe Bereiche stehender Binnengewässer "
        "einschließlich ihrer Ufer (einschließlich des Bodensees), "
        "Moorgewässer",
        "#aec7e8",
    ),
    (
        115,
        "biotope",
        "Trocken- und Magerrasen, Wacholder- Zwergstrauch- und Ginsterheiden "
        "jeweils einschließlich ihrer Staudensäume",
        "#ffbb78",
    ),
    (
        116,
        "biotope",
        "Gebüsche und naturnahe Wälder trockenwarmer Standorte "
        "jeweils einschließlich ihrer Staudensäume",
        "#ff7f0e",
    ),
    (
        117,
        "biotope",
        "Felsbildungen, Block-, Schutt- und Geröllhalden, Höhlen, Dolinen, "
        "Binnendünen, Lehm- und Lösswände",
        "#c7c7c7",
    ),
    (118, "biotope", "Feldhecken, Feldgehölze", "#2ca02c"),
    (119, "biotope", "Hohlwege, Trockenmauern, Steinriegel", "#c49c94"),
    (120, "biotope", "Krummholzgebüsche", "#dbdb8d"),
    (
        121,
        "biotope",
        "Magere Flachland-Mähwiesen und Berg-Mähwiesen",
        "#bcbd22",
    ),
    (
        131,
        "biotope",
        "Naturnahe Schlucht-, Blockhalden- und Hangschuttwälder, "
        "regional seltene naturnahe Waldgesellschaften",
        "#98df8a",
    ),
    (
        132,
        "biotope",
        "Tobel und Klingen im Wald, Kare und Toteislöcher im Wald "
        "mit naturnaher Begleitvegetation",
        "#9467bd",
    ),
    (
        133,
        "biotope",
        "Wälder als Reste historischer Bewirtschaftungsformen "
        "mit naturnaher Begleitvegetation",
        "#c5b0d5",
    ),
    (134, "biotope", "Strukturreiche Waldränder", "#e377c2"),
    (140, "biotope", "Nicht bekannt", "#f7b6d2"),
]
IGNORE_ID = 0  # land use border zones count as background
# inward buffer in m per land use class
BORDER_BUFFERS = {
    "Ackerland": 5.0,
    "Grünland": 5.0,
    "Laubwald": 3.0,
    "Nadelwald": 3.0,
    "Mischwald": 3.0,
}
LANDUSE_IDS = {
    name: cid for cid, group, name, _ in CLASSES if group == "landuse"
}
LANDUSE_COLORS = {
    name: color for _, group, name, color in CLASSES if group == "landuse"
}
BIOTOPE_COLORS = {
    cid - 100: color for cid, group, _, color in CLASSES if group == "biotope"
}  # by BIOTOPTY01


# training labels: (label, name, source ids from CLASSES, color); 0 =
# background, ignored in training
LABELS = [
    (0, "Hintergrund", [0, 13], "#000000"),
    (1, "Ackerland", [1], "#f0d050"),
    (2, "Grünland", [2, 18, 112], "#a8e070"),  # + Unland, Streu- und Nasswiesen
    (3, "Streuobstwiese", [3], "#d0f080"),
    (4, "Streuobstacker", [4], "#e0e080"),
    (5, "Weingarten", [6], "#b06090"),
    (6, "Obstplantage", [7], "#c0d040"),
    (7, "Landwirtschaft (unbestimmt)", [9], "#e8e0a0"),
    (
        8,
        "Wald",
        [10, 11, 12, 133, 134],
        "#208048",
    ),  # Laub-, Nadel-, Mischwald, hist. Waldformen, Waldränder
    (
        9,
        "Gewässer",
        [19, 113, 24],
        "#3080e0",
    ),  # + Quellen, naturnahe Fließgewässer, small waters
    (10, "Moore, Sümpfe, Röhrichte, Riede", [16, 17, 110], "#8c564b"),
    (11, "Heiden, Trocken- und Magerrasen", [15, 115], "#ffbb78"),
    (12, "Feldhecken, Feldgehölze, Gehölze", [14, 118], "#2ca02c"),
    (13, "Bruch-, Sumpf- und Auwälder", [111], "#17becf"),
    (14, "Altarme, naturnahe Stillgewässer", [114], "#aec7e8"),
    (15, "Gebüsche und Wälder trockenwarmer Standorte", [116], "#ff7f0e"),
    (16, "Felsen, Block-, Schutt- und Geröllhalden", [117], "#c7c7c7"),
    (17, "Hohlwege, Trockenmauern, Steinriegel", [119], "#c49c94"),
    (
        18,
        "Magere Flachland- und Berg-Mähwiesen",
        [121, 8],
        "#bcbd22",
    ),  # + Brachland
    (19, "Schlucht-, Blockhalden- und Hangschuttwälder", [131], "#98df8a"),
    (20, "Tobel, Klingen, Kare, Toteislöcher im Wald", [132], "#9467bd"),
    (
        21,
        "Siedlung und Verkehr",
        [20, 21, 22, 23, 5],
        "#e05040",
    ),  # + Gartenland
]
# labels that stand for biotopes (for metrics); Grünland, Wald and Gewässer also
# hold a few
# merged biotope groups but are mainly land use
BIOTOPE_LABELS = list(range(10, 21))
UNDRAWN_BIOTOPES = [100, 120, 140]  # land use underneath shows through
# Biotopes that can hide unmapped under a land use label (partial-label loss,
# --partial-weight):
# the survey is incomplete, so "Grünland" may really be an unmapped Mähwiese.
# Derived from 1500
# samples: biotope b is listed under land use l if >= 3 % of b's pixels lie on
# l, or b covers
# >= 0.5 % of l (ALKIS land use underneath the mapped biotopes,
# mask_landuse.png).
# Siedlung und Verkehr and the biotope labels themselves stay exact.
HIDDEN_BIOTOPES = {
    # Ackerland (1) and Weingarten (5) left out on purpose: 3.5 % of Ackerland
    # is mapped Mähwiese and
    # Weingarten holds Trockenmauern, but biotopes predicted on them should
    # still count as wrong
    2: [10, 11, 12, 13, 14, 15, 16, 17, 18],  # Grünland: 23 % mapped biotope
    8: [10, 11, 12, 13, 14, 15, 16, 17, 19, 20],  # Wald
    9: [10, 13, 14],  # Gewässer
}
LABEL_OF = np.zeros(
    256, dtype="uint8"
)  # source id -> training label; unlisted ids -> 0
for _label, _, _sources, _ in LABELS:
    LABEL_OF[_sources] = _label


def palette(table=None):
    """Builds a flat 256 x RGB palette for PIL "P" images.

    Args:
        table: CLASSES (default) or LABELS.

    Returns:
        List of 768 ints.
    """
    pal = [0] * 768
    for cid, *_, color in table or CLASSES:
        pal[cid * 3 : cid * 3 + 3] = [
            int(color[i : i + 2], 16) for i in (1, 3, 5)
        ]
    return pal


def write_class_table(path):
    """Writes the source id table and the training label table as CSV.

    Args:
        path: Target of the source id table; labels.csv is written next to it.
    """
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "group", "name", "color"])
        w.writerows(CLASSES)
    with open(
        pathlib.Path(path).with_name("labels.csv"),
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.writer(f)
        w.writerow(["label", "name", "source_ids", "color"])
        w.writerows(
            (label, name, " ".join(map(str, src)), color)
            for label, name, src, color in LABELS
        )


def load_biotopes(biotope_dir, bounds):
    """Reads the LUBW open land and forest biotope polygons.

    Args:
        biotope_dir: Folder with the LUBW shapefiles.
        bounds: (xmin, ymin, xmax, ymax) in EPSG:25832.

    Returns:
        GeoDataFrame clipped to bounds, with a ``linestyle`` column per layer.
    """
    frames = []
    for layer, style in LAYERS.items():
        g = gpd.read_file(
            pathlib.Path(biotope_dir) / f"{layer}.shp", bbox=bounds
        )
        g["linestyle"] = style
        frames.append(g)
    g = gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True), crs=frames[0].crs
    )
    return g.clip(bounds)


def nas_to_landuse(xml):
    """Reads the land use layers of an ALKIS NAS file.

    Args:
        xml: Path of the NAS XML file.

    Returns:
        GeoDataFrame with columns landuse and geometry (EPSG:25832).
    """
    # GDAL's GML driver reads NAS; it caches the schema in a .gfs file next to
    # the xml
    layers = dict(pyogrio.list_layers(xml))
    frames = []
    for layer, label in LANDUSE_LAYERS.items():
        if layer not in layers:
            continue
        g = gpd.read_file(xml, layer=layer)
        if g.empty:
            continue
        if isinstance(label, dict):
            veg = (
                g["vegetationsmerkmal"]
                if "vegetationsmerkmal" in g
                else pd.Series(None, index=g.index)
            )
            g["landuse"] = veg.map(
                lambda v, codes=label: codes.get(
                    None if pd.isna(v) else str(v), codes[None]
                )
            )
        else:
            g["landuse"] = label
        # NAS files carry no CRS tag that GDAL resolves; ALKIS BW is
        # ETRS89/UTM32
        frames.append(
            g[["landuse", "geometry"]].set_crs(
                "EPSG:25832", allow_override=True
            )
        )
    if not frames:
        return gpd.GeoDataFrame({"landuse": []}, geometry=[], crs="EPSG:25832")
    return gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True), crs="EPSG:25832"
    )


_EXTENTS = {}


def gpkgs_in(folder, bounds):
    """Lists the GeoPackages of a folder that intersect bounds.

    Extents are cached in <folder>/_extents.json.

    Args:
        folder: Folder with one GeoPackage per Gemarkung.
        bounds: (xmin, ymin, xmax, ymax) in EPSG:25832.

    Returns:
        List of GeoPackage paths.
    """
    folder = pathlib.Path(folder)
    if folder not in _EXTENTS:
        cache = folder / "_extents.json"
        files = sorted(
            f
            for f in folder.glob("*.gpkg")
            if not f.name.endswith(".part.gpkg")
        )
        ext = json.loads(cache.read_text()) if cache.exists() else {}
        if set(ext) != {f.name for f in files}:
            ext = {}
            for f in files:
                tb = pyogrio.read_info(f, force_total_bounds=True)[
                    "total_bounds"
                ]
                ext[f.name] = (
                    list(map(float, tb))
                    if tb is not None
                    else [1e12, 1e12, -1e12, -1e12]
                )  # empty: never
            cache.write_text(json.dumps(ext))
        _EXTENTS[folder] = ext
    x0, y0, x1, y1 = bounds
    return [
        folder / n
        for n, (a, b, c, d) in _EXTENTS[folder].items()
        if a <= x1 and c >= x0 and b <= y1 and d >= y0
    ]


def load_landuse(landuse_dir, bounds):
    """Reads the ALKIS land use polygons within bounds.

    Args:
        landuse_dir: Folder with the land use GeoPackages.
        bounds: (xmin, ymin, xmax, ymax) in EPSG:25832.

    Returns:
        GeoDataFrame with columns landuse and geometry, clipped to bounds.
    """
    frames = []
    for gpkg in gpkgs_in(landuse_dir, bounds):
        g = gpd.read_file(gpkg, bbox=bounds)
        if g.empty:
            continue
        frames.append(g)
    if not frames:
        return gpd.GeoDataFrame({"landuse": []}, geometry=[], crs="EPSG:25832")
    g = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:25832")
    return g.clip(bounds)


def landuse_border_zone(landuse, buffers=BORDER_BUFFERS):
    """Builds the ignored border strips of the land use classes.

    ALKIS borders are not exact on the ground, and unmapped biotopes (hedges,
    field margins, forest edges) lie on them, so each class in buffers loses an
    inner strip of its own width.

    Args:
        landuse: Land use GeoDataFrame.
        buffers: Strip width in m per land use name.

    Returns:
        GeoSeries of border strips.
    """
    zones = []
    for name, width in buffers.items():
        g = landuse[landuse["landuse"] == name]
        if g.empty:
            continue
        area = (
            g.geometry.make_valid().union_all()
        )  # merge neighbouring parcels of the same class
        zone = area.difference(area.buffer(-width))
        if not zone.is_empty:
            zones.append(zone)
    return gpd.GeoSeries(zones, crs=landuse.crs)


def landuse_shapes(landuse_dir, bounds, buffers=BORDER_BUFFERS):
    """Builds (geometry, class id) pairs for the land use mask.

    Polygons are read with a margin wider than the largest buffer, so the cut at
    the edge does not create a border zone inside bounds.

    Args:
        landuse_dir: Folder with the land use GeoPackages.
        bounds: (xmin, ymin, xmax, ymax) in EPSG:25832.
        buffers: Border strip width in m per land use name.

    Returns:
        List of (geometry, id): land use, then border zones, then small waters.
    """
    m = max(buffers.values(), default=0) + 1
    landuse = load_landuse(
        landuse_dir,
        (bounds[0] - m, bounds[1] - m, bounds[2] + m, bounds[3] + m),
    )
    shapes = [
        (geom, LANDUSE_IDS[lu])
        for geom, lu in zip(landuse.geometry, landuse["landuse"])
    ]
    shapes += [
        (zone, IGNORE_ID) for zone in landuse_border_zone(landuse, buffers)
    ]
    shapes += small_water_shapes(paths.SMALL_WATER_DIR, landuse, bounds)
    return shapes


SMALL_WATER_HALF_WIDTH = 1.0  # m, lines (streams, ditches) are drawn 2 m wide
SMALL_WATER_LAND = [
    "Ackerland",
    "Grünland",
    "Brachland",
    "Unland",
    "Landwirtschaft",
    "Streuobstwiese",
    "Streuobstacker",
    "Heide",
    "Moor",
    "Sumpf",
]


def small_water_shapes(folder, landuse, bounds):
    """Builds shapes of small streams, ditches and ponds over open land.

    Under forest, settlement or vineyards such water is usually not visible in
    the aerial image, so it is only drawn over SMALL_WATER_LAND.

    Args:
        folder: Folder with the small water GeoPackages (alkis_extras.py).
        landuse: Land use GeoDataFrame of the area.
        bounds: (xmin, ymin, xmax, ymax) in EPSG:25832.

    Returns:
        List of (geometry, Kleingewässer id).
    """
    if not pathlib.Path(folder).exists():
        return []
    frames = [gpd.read_file(f, bbox=bounds) for f in gpkgs_in(folder, bounds)]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return []
    water = pd.concat(frames, ignore_index=True).geometry
    water = water.where(
        water.geom_type.str.contains("Polygon"),
        water.buffer(SMALL_WATER_HALF_WIDTH, cap_style="flat"),
    )
    open_land = (
        landuse[landuse["landuse"].isin(SMALL_WATER_LAND)]
        .geometry.make_valid()
        .union_all()
    )
    if open_land.is_empty:
        return []
    cid = LANDUSE_IDS["Kleingewässer"]
    out = []
    for g in water:
        g = g.intersection(open_land)
        if not g.is_empty:
            out.append((g, cid))
    return out


def combine_masks(landuse, biotope):
    """Combines land use and biotope masks into the training mask.

    Args:
        landuse: Land use mask (source ids, 0 = border zone).
        biotope: Biotope mask (source ids).

    Returns:
        Training label mask (uint8).
    """
    drawn = (biotope > 0) & ~np.isin(biotope, UNDRAWN_BIOTOPES)
    return LABEL_OF[np.where(drawn, biotope, landuse)]
