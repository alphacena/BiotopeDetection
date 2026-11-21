"""Draws statewide overview maps of the species map on a 2 km grid.

Maps: expected plant species, expected ZAK animal species and candidate area
per cell. Writes species_overview.png and species_grid.csv next to the
GeoPackage and stores default QGIS styles in it.

Usage:
    python -m biotope_detection.species.overview
"""

import argparse
import pathlib
import sqlite3

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio
from matplotlib.colors import BoundaryNorm
from matplotlib.colors import ListedColormap
from shapely.geometry import box

from biotope_detection import paths

# sequential blue ramp, light -> dark (dataviz reference palette); lightest step
# = near zero
BLUE = [
    "#cde2fb",
    "#9ec5f4",
    "#6da7ec",
    "#3987e5",
    "#256abf",
    "#184f95",
    "#0d366b",
]
N_CLASSES = len(BLUE)
SURFACE, INK, MUTED = "#fcfcfb", "#1f1f1e", "#6b6a66"


def grid_sets(x, y, lists, cell, x0, y0):
    """Collects species sets per grid cell.

    Args:
        x: Point eastings.
        y: Point northings.
        lists: ';'-separated species lists.
        cell: Cell size in m.
        x0: Grid origin easting.
        y0: Grid origin northing.

    Returns:
        Dict (i, j) -> set of names.
    """
    out = {}
    ij = zip(((x - x0) // cell).astype(int), ((y - y0) // cell).astype(int))
    for k, s in zip(ij, lists):
        if isinstance(s, str) and s:
            out.setdefault(k, set()).update(n.strip() for n in s.split(";"))
    return out


def quantile_bounds(values, n=N_CLASSES):
    """Computes class bounds with about equal cell counts.

    Args:
        values: Cell values.
        n: Number of classes.

    Returns:
        Rounded, increasing bounds.
    """
    q = np.quantile(np.asarray(values, float), np.linspace(0, 1, n + 1))
    step = 10 ** max(0, int(np.log10(max(q[-1], 1))) - 1)
    b = np.unique(np.round(q / step) * step)
    b[0] = min(b[0], 1)
    return list(b) if len(b) > 2 else [1, max(2, q[-1])]


def panel(ax, grid, shape, title, unit, bounds=None):
    """Draws one map panel with a colour bar.

    Args:
        ax: Matplotlib axes.
        grid: Dict (i, j) -> value.
        shape: (rows, cols) of the grid.
        title: Panel title.
        unit: Colour bar label.
        bounds: Class bounds; quantiles if None.
    """
    auto = bounds is None
    bounds = bounds or quantile_bounds(list(grid.values()))
    arr = np.full(shape, np.nan)
    for (i, j), v in grid.items():
        if 0 <= j < shape[0] and 0 <= i < shape[1]:
            arr[j, i] = v
    cmap = ListedColormap(BLUE)
    cmap.set_bad(SURFACE)
    cmap.set_over(BLUE[-1])
    norm = BoundaryNorm(bounds, cmap.N)
    im = ax.imshow(
        arr, origin="lower", cmap=cmap, norm=norm, interpolation="nearest"
    )
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=6)
    ax.set_axis_off()
    cb = plt.colorbar(
        im,
        ax=ax,
        orientation="horizontal",
        fraction=0.04,
        pad=0.02,
        aspect=30,
        extend="max",
    )
    cb.set_label(
        unit + (" (classes: equal numbers of cells)" if auto else ""),
        fontsize=8,
        color=MUTED,
    )
    cb.ax.tick_params(labelsize=7, colors=MUTED, length=0)
    cb.outline.set_visible(False)


def qml_graduated(attr, bounds, labels, outline=True):
    """Builds a minimal QGIS graduated fill style.

    Args:
        attr: Attribute to classify.
        bounds: Class bounds.
        labels: Class labels.
        outline: Draw polygon outlines.

    Returns:
        QML text.
    """
    syms, ranges = [], []
    for k, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        color = BLUE[min(k, len(BLUE) - 1)]
        r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
        stroke = "35,35,35,80" if outline else "0,0,0,0"
        syms.append(
            f'<symbol type="fill" name="{k}" alpha="1">'
            '<layer class="SimpleFill" enabled="1"><Option type="Map">'
            f'<Option name="color" type="QString" value="{r},{g},{b},255"/>'
            '<Option name="outline_color" type="QString" '
            f'value="{stroke}"/>'
            '<Option name="outline_width" type="QString" value="0.1"/>'
            '<Option name="style" type="QString" value="solid"/>'
            "</Option></layer></symbol>"
        )
        ranges.append(
            f'<range lower="{lo}" upper="{hi}" symbol="{k}" '
            f'label="{labels[k]}" render="true"/>'
        )
    return f'''<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34" styleCategories="Symbology">
<renderer-v2 type="graduatedSymbol" attr="{attr}"
 graduatedMethod="GraduatedColor" symbollevels="0" enableorderby="0">
<ranges>{"".join(ranges)}</ranges><symbols>{"".join(syms)}</symbols></renderer-v2>
</qgis>'''


def write_styles(gpkg):
    """Stores default QGIS styles in the GeoPackage.

    Args:
        gpkg: Species map GeoPackage.
    """
    styles = {
        "biotopes": (
            "n_flora",
            [0, 5, 10, 20, 30, 45, 60, 1000],
            ["0-4", "5-9", "10-19", "20-29", "30-44", "45-59", "60+"],
            "Expected plant species",
        ),
        "potential": (
            "candidate_score",
            [0.0001, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.01],
            [
                "0-0.2",
                "0.2-0.35",
                "0.35-0.5",
                "0.5-0.65",
                "0.65-0.8",
                "0.8-0.9",
                "0.9-1",
            ],
            "Candidate areas (special sites, not yet mapped)",
        ),
    }
    con = sqlite3.connect(gpkg)
    con.execute(
        """CREATE TABLE IF NOT EXISTS layer_styles (
            id INTEGER PRIMARY KEY AUTOINCREMENT, f_table_catalog TEXT,
            f_table_schema TEXT, f_table_name TEXT, f_geometry_column TEXT,
            styleName TEXT, styleQML TEXT, styleSLD TEXT,
            useAsDefault BOOLEAN, description TEXT, owner TEXT, ui TEXT,
            update_time DATETIME DEFAULT CURRENT_TIMESTAMP)"""
    )
    for layer, (attr, bounds, labels, desc) in styles.items():
        con.execute("DELETE FROM layer_styles WHERE f_table_name = ?", (layer,))
        con.execute(
            """INSERT INTO layer_styles (f_table_catalog, f_table_schema,
            f_table_name, f_geometry_column, styleName, styleQML, styleSLD,
            useAsDefault, description, owner)
            VALUES ('', '', ?, 'geom', ?, ?, '', 1, ?, '')""",
            (
                layer,
                desc,
                qml_graduated(
                    attr, bounds, labels, outline=layer == "biotopes"
                ),
                desc,
            ),
        )
    con.commit()
    con.close()


def main():
    """Draws the overview maps and writes the grid CSV and styles."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--gpkg", default=str(paths.SPECIES_DIR / "species_map.gpkg")
    )
    p.add_argument("--cell", type=float, default=2000)
    a = p.parse_args()
    gpkg = pathlib.Path(a.gpkg)

    b = pyogrio.read_dataframe(
        gpkg, layer="biotopes", columns=["flora", "fauna"]
    )
    pts = b.geometry.representative_point()
    x, y = pts.x.to_numpy(), pts.y.to_numpy()
    s = pyogrio.read_dataframe(
        gpkg, layer="potential", columns=["area_ha", "candidate_score"]
    )
    sp = s.geometry.representative_point()
    x0, y0 = min(x.min(), sp.x.min()), min(y.min(), sp.y.min())
    x1, y1 = max(x.max(), sp.x.max()), max(y.max(), sp.y.max())
    shape = (int((y1 - y0) // a.cell) + 1, int((x1 - x0) // a.cell) + 1)

    flora = {
        k: len(v) for k, v in grid_sets(x, y, b.flora, a.cell, x0, y0).items()
    }
    fauna = {
        k: len(v) for k, v in grid_sets(x, y, b.fauna, a.cell, x0, y0).items()
    }
    # candidate area per cell: soil units cut by the grid (units are often
    # larger than a cell)
    cand = s[s.candidate_score >= 0.5][["geometry"]]
    cells = [
        (
            i,
            j,
            box(
                x0 + i * a.cell,
                y0 + j * a.cell,
                x0 + (i + 1) * a.cell,
                y0 + (j + 1) * a.cell,
            ),
        )
        for j in range(shape[0])
        for i in range(shape[1])
    ]
    grid = gpd.GeoDataFrame(
        {"i": [c[0] for c in cells], "j": [c[1] for c in cells]},
        geometry=[c[2] for c in cells],
        crs=s.crs,
    )
    cut = gpd.overlay(cand, grid, how="intersection", keep_geom_type=True)
    area = (
        cut.assign(ha=cut.geometry.area / 1e4).groupby(["i", "j"]).ha.sum()
    ).to_dict()

    rows = sorted(set(flora) | set(fauna) | set(area))
    pd.DataFrame(
        [
            (
                i,
                j,
                x0 + (i + 0.5) * a.cell,
                y0 + (j + 0.5) * a.cell,
                flora.get((i, j), 0),
                fauna.get((i, j), 0),
                round(area.get((i, j), 0), 1),
            )
            for i, j in rows
        ],
        columns=[
            "i",
            "j",
            "x_utm32",
            "y_utm32",
            "plants",
            "animals",
            "candidate_ha",
        ],
    ).to_csv(gpkg.parent / "species_grid.csv", index=False)

    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "figure.facecolor": SURFACE}
    )
    fig, axes = plt.subplots(1, 3, figsize=(16, 7.2))
    km = int(a.cell / 1000)
    panel(
        axes[0],
        flora,
        shape,
        f"Expected plant species ({km} km cells)",
        "distinct characteristic plants of the mapped biotopes",
    )
    panel(
        axes[1],
        fauna,
        shape,
        f"Expected target animal species ({km} km cells)",
        "distinct ZAK target species of the mapped biotopes",
    )
    panel(
        axes[2],
        area,
        shape,
        f"Candidate areas, not yet mapped ({km} km cells)",
        "ha of soil units with candidate score ≥ 0.5",
        [1, 10, 25, 50, 100, 150, 200, 300],
    )
    fig.suptitle(
        "Baden-Württemberg: expected species of the mapped biotopes and "
        "potential special sites",
        x=0.01,
        ha="left",
        fontsize=13,
        color=INK,
    )
    fig.text(
        0.01,
        0.02,
        "Sources: LUBW Biotopkartierung, Kartieranleitung, "
        "FFH-Lebensraumtypen, Zielartenkonzept; "
        "LGRB BK50; EIVE 1.0; GBIF; BKG VG250",
        fontsize=7,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(gpkg.parent / "species_overview.png", dpi=130)
    write_styles(gpkg)
    print(
        f"-> {gpkg.parent / 'species_overview.png'}, "
        f"{gpkg.parent / 'species_grid.csv'}, styles in {gpkg}"
    )


if __name__ == "__main__":
    main()
