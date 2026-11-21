"""Project paths shared by all modules.

Every default path is resolved against the project root, so the modules work
from any working directory.
"""

import pathlib

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATASET_DIR = DATA_DIR / "dataset"
REFERENCE_DIR = DATA_DIR / "reference"
EXAMPLES_DIR = DATA_DIR / "examples"
TILES_CSV = DATA_DIR / "training_tiles.csv"
BIOTOPE_DIR = DATA_DIR / "BiotopeLandesweit"
LANDUSE_DIR = DATA_DIR / "Landnutzung"
PARCEL_DIR = DATA_DIR / "Flurstuecke"
SMALL_WATER_DIR = DATA_DIR / "Kleingewaesser"
SPECIES_DIR = DATA_DIR / "species"
RUNS_DIR = PROJECT_ROOT / "runs"
OUTPUT_DIR = PROJECT_ROOT / "output"
# LUBW orchard tree survey (Streuobsterhebung), downloaded manually.
TREES_SHP = (
    pathlib.Path.home()
    / "Downloads"
    / "Streuobsterhebung_Fernerkundung"
    / "Streuobst_Klassen3bis5.shp"
)


def sample_roots():
    """Lists every folder that holds sample folders.

    Returns:
        Training dataset, example datasets and the reference area, in this
        order.
    """
    return [
        DATASET_DIR,
        *sorted(EXAMPLES_DIR.glob("*/dataset")),
        REFERENCE_DIR,
    ]
