# Biotope Detection

Semantic segmentation of **protected biotopes and land use** in aerial images of
Baden-Württemberg, Germany. A U-Net looks at 20 cm orthophotos plus terrain
channels and assigns every pixel one of 21 classes: 11 biotope groups of the
state biotope survey, 9 land use classes and "settlement and traffic".

The labels come from two public sources: the LUBW biotope survey
(Offenland- und Waldbiotopkartierung) and the ALKIS cadastre (actual land use).
The model is meant to point out **biotopes that the survey has not mapped
yet**, so most of the work below deals with incomplete and noisy labels.

![Leonberg, 2 km tile 499/5402 (not in training): training mask and prediction](docs/images/leonberg_overlay.jpg)

*Example area: the south-western 2 km tile of the Leonberg extract (UTM 499 000 /
5 402 000, four 1 km samples). Left: the training mask, right: the prediction
of `20261106_194139_streuobst_weinacker_2` from aerial image, wetness index and
vegetation height. Details in [Example area Leonberg](#example-area-leonberg).*

---

## Contents

1. [What I trained](#what-i-trained)
2. [Example area Leonberg](#example-area-leonberg)
3. [Results](#results)
4. [Roadblocks and how I solved them](#roadblocks-and-how-i-solved-them)
5. [What improved accuracy and what did not](#what-improved-accuracy-and-what-did-not)
6. [Installation](#installation)
7. [Data sources](#data-sources)
8. [Data preparation](#data-preparation)
9. [Training locally](#training-locally)
10. [Running the model locally](#running-the-model-locally)
11. [Project structure](#project-structure)

---

## What I trained

| | |
|---|---|
| Model | U-Net (`segmentation_models_pytorch`) with an ImageNet-pretrained ResNet34 encoder, 24.4 M parameters |
| Input | 5 channels at 0.4 m per pixel: red, green, blue, topographic wetness index (TWI), vegetation height |
| Crop | 1024 × 1024 px at 0.2 m (204.8 m), reduced to 512 × 512 px at 0.4 m |
| Output | 22 labels (label 0 = background / ignored, see table below) |
| Loss | Cross-entropy + soft Dice, label 0 ignored |
| Optimiser | AdamW, learning rate 3e-4, 1 epoch linear warm-up, cosine decay, bf16 mixed precision |
| Data | 2500 selected 2 km tiles (70 / 15 / 15 % train / validation / test, split by 30 km region) |
| Hardware | One RTX 5070 Ti (16 GB), 16 CPU cores, 30 GB RAM; ~115 crops/s, ~12.5 h for 30 epochs |

**Training labels** (`biotope_detection/annotations.py`):

| Label | Name | Source |
|---|---|---|
| 0 | Background (ignored) | No data, land use border zones, unspecified forest |
| 1 | Ackerland (arable land) | ALKIS |
| 2 | Grünland (grassland) | ALKIS grassland + Unland + wet meadow biotopes |
| 3 | Streuobstwiese (meadow orchard) | Derived from the LUBW orchard tree survey |
| 4 | Streuobstacker | ALKIS (practically unused) |
| 5 | Weingarten (vineyard) | ALKIS |
| 6 | Obstplantage (fruit plantation) | ALKIS |
| 7 | Landwirtschaft (unspecified agriculture) | ALKIS |
| 8 | Wald (forest) | ALKIS deciduous / coniferous / mixed + historic forest uses + forest edges |
| 9 | Gewässer (water) | ALKIS + springs and natural streams + small waters |
| 10–20 | Biotope groups | LUBW biotope survey (moors, dry grassland, hedges, alluvial forests, still waters, dry shrubs, rocks, dry-stone walls, lean hay meadows, ravine forests, gorges) |
| 21 | Siedlung und Verkehr (settlement and traffic) | ALKIS settlement, industry, sport, traffic, gardens |

## Example area Leonberg

The figures use the south-western of the nine 2 km tiles extracted around
Leonberg (`data/examples/leonberg/dataset/dop20rgbi_32_{499,500}_{5402,5403}_1_bw_2025`).
This tile is not in `data/training_tiles.csv` and was never trained on; its
eastern neighbour (501/5402) is a training tile, so the area lies in a training
region. It holds a motorway, an industrial area, arable land, forest and large
meadow orchards with a few vineyard plots.

**Model input.** The model sees five channels, each reduced from 0.2 m to
0.4 m per pixel: red, green and blue of the aerial image, the topographic
wetness index (computed from the 1 m terrain model; high values = places where
water collects, e.g. valley floors and streams) and vegetation height (surface
model minus terrain model, i.e. height of trees, hedges and buildings above
ground). Nothing else, in particular no land use or survey data, is given to
the model at prediction time.

![Model input: aerial image, wetness index, vegetation height](docs/images/leonberg_inputs.jpg)

**Training mask.** The mask the model learns from is not one dataset but a
combination of several, plus my own corrections:

1. **ALKIS land use** (cadastre) gives a class for every parcel. A 5 m strip
   inside fields and grassland and a 3 m strip inside forests is set to
   "ignore" (dark), because cadastre borders are imprecise and unmapped hedges
   and field margins lie exactly there.
2. **LUBW biotope survey** (open land and forest biotope polygons) covers only
   the mapped protected biotopes, a few percent of the area.
3. Both are merged into the 22 training labels (`mask.png`): where a biotope
   is mapped it replaces the land use.
4. **Corrections** on top: meadow orchards derived from the LUBW orchard tree
   survey (ALKIS called many of them arable land or grassland), the vineyard
   rule (dry-stone wall biotopes inside ALKIS vineyards become vineyard; no
   such pixels in this tile) and hand labels drawn in the viewer (here: the
   vineyard plots on the orchard slope).
5. The result is the **training mask**. All derived labels are applied when
   the mask is read (`dataset.read_mask`); the original files stay unchanged.

![How the training mask is built from land use, biotope survey and corrections](docs/images/leonberg_labels.jpg)

**Result.** `20261106_194139_streuobst_weinacker_2` (trained with the orchard
labels) reaches pixel accuracy 0.846 and mIoU 0.349 (biotope 0.108, land use
0.625) on this tile. Per class: forest 0.94, settlement and traffic 0.82,
arable land 0.71, vineyard 0.58, meadow orchard 0.45, water 0.44, grassland
0.43, hedges 0.39, lean hay meadows 0.24, alluvial forests 0.20. The model
predicts the whole terraced orchard slope as dry-stone walls (IoU 0.02), the
pattern the vineyard rule fixes in the labels, and misses the small ravine
forest and gorge biotopes in the forest. The recommended model
`20261105_194022_rgb_twi_veg` predates the orchard labels and reaches 0.800 /
0.272 here, because it has never seen the orchard label.

![Leonberg: training mask, prediction, errors](docs/images/leonberg_comparison.jpg)

## Results

Mean Intersection over Union (mIoU) is the average overlap between prediction
and label over all classes; "biotope" and "land use" average only over those
classes. All numbers are on held-out regions.

### Training runs (validation split, best epoch)

| Run | Train samples | Inputs | Encoder | Epochs | mIoU | Biotope | Land use |
|---|---|---|---|---|---|---|---|
| `20261103_120715_run` | 560 | 8 channels | ResNet34 | 60 | 0.216 (31 labels) | 0.172 | 0.276 |
| `20261103_154224_merged_labels` | 560 | 8 channels | ResNet34 | 60 | 0.307 | 0.220 | 0.467 |
| `20261104_080625_run` | 2800 | 8 channels | ResNet34 | 60 | **0.378** | 0.242 | 0.627 |
| `20261104_203727_convnext_tiny` | 2800 | 8 channels | ConvNeXt-Tiny | 60 | 0.364 | 0.216 | 0.636 |
| `20261105_194022_rgb_twi_veg` | 7224 | 5 channels | ResNet34 | 30 | **0.378** | 0.240 | 0.632 |
| `20261106_085837_partial05` | fine-tune | 5 channels | ResNet34 | 5 | 0.353 | 0.223 | 0.592 |
| `20261106_194139_streuobst_weinacker_2` | 7224 + orchard labels | 5 channels | ResNet34 | 30 | 0.377 | 0.235 | 0.599 |
| `20261107_094902_streuobst_weinacker_finetune` | fine-tune | 5 channels | ResNet34 | 5 | 0.362 | 0.226 | 0.577 |

The validation split grew with the dataset (120 → 588 → 1360 samples), so rows
with different data sizes are not strictly comparable.

### Test split

| Model | Test samples | mIoU | Biotope | Land use | Pixel accuracy | Macro F1 |
|---|---|---|---|---|---|---|
| `20261104_080625_run` (8 channels) | 1416 | 0.373 | 0.238 | 0.586 | 0.808 | 0.494 |
| `20261105_194022_rgb_twi_veg` (5 channels) | 1416 | **0.383** | 0.248 | 0.594 | 0.808 | 0.506 |
| `20261105_194022_rgb_twi_veg`, re-evaluated 2026-11-19 | 764 | 0.359 | 0.243 | 0.519 | 0.800 | 0.475 |

The re-evaluation runs on the samples currently on disk and on the current
labels, which include the derived meadow orchard label. That model was trained
before orchard labels existed and scores 0 on them, which explains the lower
land use mean.

Per-class IoU on the test split (`20261105_194022_rgb_twi_veg`): forest 0.90,
settlement 0.78, vineyard 0.77, arable land 0.71, grassland 0.53, water 0.48,
dry-stone walls 0.41, gorges 0.33, moors 0.30, dry grassland 0.30, hedges 0.30,
alluvial forests 0.29, still waters 0.28, lean hay meadows 0.19, ravine forests
0.15, rocks 0.10, dry shrubs 0.07.

![Training curves](docs/images/curves.png)
![Per-class metrics of the best epoch](docs/images/classes.png)

**Reference area Heddesbach** (never used in training, `20261105_194022_rgb_twi_veg`):
pixel accuracy 0.846, mIoU 0.296. Land use and settlement are reliable;
biotopes are found at the right places but their outlines follow the image
rather than the survey polygons. The area touches the border to Hesse, where the
Baden-Württemberg data ends, so its south-eastern corner is unlabelled; it is
therefore no longer used as the README example.

## Roadblocks and how I solved them

### Getting the data

- **No download API.** The LGL Open GeoData portal serves static zips per
  2 km tile without documentation. I reverse-engineered the URL scheme and
  tested request stability with 100 tiles before downloading at scale. All
  downloaders are resumable, retry with exponential backoff and record tiles
  the server does not have (`missing.txt`).
- **ALKIS files are huge.** A single cadastre file (NAS XML) is up to 1.5 GB.
  Each one is reduced to its land use polygons (1–15 MB GeoPackage) right after
  download. GDAL's GML reader picks a point instead of the parcel polygon, so
  parcels and small waters are read with an own XML parser (`alkis_extras.py`).
- **Disk space.** The statewide terrain model is 62 GB, HAND and TWI would be
  190 GB lossless. HAND and TWI are stored with bounded-error LERC compression
  (56 GB). Raw aerial tiles are deleted as soon as their samples are written,
  and download and processing overlap with a bounded buffer of raw tiles.

### Terrain channels

- **Flow routing needs upstream terrain.** Height above nearest drainage (HAND)
  and the wetness index are computed in blocks of 6 × 6 tiles plus a 2-tile
  margin (20 km windows, ~17 GB RAM), a trade-off between memory and cut-off
  catchments.
- **Culverts and embankments block flow.** Mapped streams from the ATKIS water
  network are burned 2 m into the terrain before routing.
- **Depression breaching ran for hours** on flat areas at the state border
  (and filling needed 25 GB). Least-cost breaching now has a 10 minute timeout
  with a fallback to fast breaching.
- **Seams between tiles.** Some aerial images are shifted by up to 0.15 m
  against the 1 km grid, which left their outermost pixel row without terrain
  values. Gaps of up to 3 px are filled from the nearest valid pixel.

### Training speed and memory

- **PNG has no random access**: decoding one 5000 × 5000 px sample takes ~1 s.
  Each loader worker keeps a pool of decoded samples and cuts 64 crops from
  each; the 2 × 2 reduction, augmentation and normalisation run batched on the
  GPU. Data wait went to 0 % at ~115 crops/s.
- **Out of memory through copy-on-write.** Loader workers forked after the
  validation set was built copied its pages and exhausted RAM. Workers are now
  started first, and validation crops go into preallocated arrays (half the
  peak memory).

### Labels

- **Too many similar classes.** The first run used 31 labels and reached
  mIoU 0.216; the model could not separate e.g. deciduous from mixed forest or
  wet meadows from grassland. Classes were merged into 22 labels.
- **Rare biotopes.** Biotopes cover a few percent of the area. Crops are
  centred on classes drawn with probability ∝ frequency^0.5 (square root
  balancing); 20 % of crops stay uniformly random for natural context. The
  Dice loss adds weight to small classes.
- **Imprecise and incomplete land use borders.** ALKIS borders do not match
  the ground exactly, and unmapped hedges and field margins lie exactly there.
  A 5 m strip inside fields and grassland and a 3 m strip inside forests is
  labelled "ignore".
- **Incomplete biotope survey.** An unmapped biotope is labelled as its land
  use, which teaches the model "no biotope here". I tried a partial-label loss
  that penalises biotope predictions on such land use less
  (`--partial-weight`), and a bias on the biotope logits at prediction time
  (see below).
- **Terraced vineyards labelled as dry-stone walls.** The survey outlines whole
  terraced slopes as wall biotopes (19 % of that label lay in vineyards). Inside
  ALKIS vineyards the label is now set to vineyard.
- **Outdated orchard data.** ALKIS called 22 of 98 ha of meadow orchards in
  Leonberg "arable land". Orchard labels are now derived from the LUBW tree
  survey (groups of ≥ 10 trees, ≥ 1500 m², snapped to parcels), raising the
  orchard IoU from 0 to 0.41.
- **Hand labels.** The viewer lets you draw polygons that override the original
  labels in training, so areas can be corrected where the survey is wrong.

## What improved accuracy and what did not

**Helped**

| Change | Effect (validation mIoU) |
|---|---|
| Merging 31 into 22 labels | 0.216 → 0.307. Remapping the predictions of the 31-label model to 22 labels gives 0.309, so the gain comes from no longer scoring indistinguishable classes, not from better features. |
| 5 × more training data (200 → 1000 tiles) | 0.307 → 0.378 |
| Wetness index and vegetation height | Removing them costs 0.090 and 0.046 mIoU |
| Derived orchard labels | Orchard IoU 0 → 0.41 at equal overall mIoU |

**Did not help (dropped)**

| Tried | Finding |
|---|---|
| Near infrared, terrain height (DEM), HAND | Removing each costs ≤ 0.012 mIoU. Dropping them allows the smaller RGB download (230 instead of 335 MB per tile) and skips their processing; the 5-channel model matches the 8-channel model (0.378). |
| ConvNeXt-Tiny encoder | 0.364 vs. 0.378 for ResNet34, 21 % slower (78 vs. 99 crops/s with the same inputs), ~70 % more GPU memory. |
| Partial-label fine-tuning | Biotope recall 0.42 → 0.60, but it behaves like a plain logit bias: a bias of 1.5 on the biotope logits gives recall 0.57 at slightly higher precision (0.35 vs. 0.31), without retraining. |
| 2500 instead of 1000 tiles | No clear gain: same validation mIoU (0.378) with 30 instead of 60 epochs, test 0.373 → 0.383. The channels were reduced at the same time, so the effect of the extra tiles is not isolated. |

![Channel importance](docs/images/channel_importance.png)
![Effect of the biotope logit bias](docs/images/logit_bias.png)

The **biotope bias** (`--biotope-bias` in prediction, slider in the viewer)
trades precision for recall: bias 0 predicts 0.90 × the mapped biotope area,
bias 1.5 predicts 1.6 × and finds 57 % instead of 42 % of the mapped biotope
pixels. Because the survey is incomplete, part of the "false" detections are
real unmapped biotopes.

## Installation

Requirements: Linux, Python 3.12, an NVIDIA GPU with ≥ 8 GB for training (the
viewer and prediction also run on CPU, slowly), ~450 GB disk for the full
dataset.

```bash
cd BiotopeDetection                # project folder (copy or clone)
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # tested versions
pip install -e .                  # makes `python -m biotope_detection...` work anywhere
```

`species/sources.py` additionally needs `pdftotext` (`apt install poppler-utils`).

## Data sources

All geodata uses ETRS89 / UTM zone 32N (EPSG:25832).

| Data | Provider | How it is obtained | Location |
|---|---|---|---|
| DOP20 aerial images (RGB / RGB + near infrared, 20 cm) | LGL Baden-Württemberg, [Open GeoData](https://opengeodata.lgl-bw.de) | Automatic, `download_tiles.py` | Raw tiles deleted after processing |
| DGM1 terrain model (1 m) | LGL Open GeoData | Automatic, `download_dgm1.py` (statewide, 9361 tiles) | `data/dgm1/` |
| DOM1 surface model (1 m) | LGL Open GeoData | Automatic, per tile during processing | Not stored |
| ALKIS cadastre (land use, parcels, small waters) | LGL Open GeoData | Automatic, per Gemarkung | `data/Landnutzung/`, `data/Flurstuecke/`, `data/Kleingewaesser/` |
| ATKIS Basis-DLM water network | LGL Open GeoData | Automatic, `download_water.py` | `data/Gewaesser/` |
| State boundary, Gemarkung lookup | LGL OGC API Features | Automatic | — |
| Biotope survey (Offenland- und Waldbiotopkartierung) | LUBW data and map service ([UDO](https://udo.lubw.baden-wuerttemberg.de)) | **Manual**: statewide shapefiles `Offenlandkartierung_polygon.shp` and `Waldbiotopkartierung_polygon.shp` | `data/BiotopeLandesweit/` |
| Orchard tree survey (Streuobsterhebung, tree classes 3–5) | LUBW | **Manual** | `~/Downloads/Streuobsterhebung_Fernerkundung/Streuobst_Klassen3bis5.shp` (`paths.TREES_SHP`) |

LGL Open GeoData is published under the Datenlizenz Deutschland – Namensnennung
2.0; check the terms of each provider before redistributing data.

The **species lookup** in the viewer (optional) additionally uses the LGRB soil
map BK50 (`data/lgrb_geodaten_dBK50/*.zip`, manual), EIVE 1.0 plant indicator
values, the LUBW target species concept (ZAK) spreadsheets and FFH habitat type
pages, the LUBW biotope mapping manual (PDF), GBIF occurrence counts and BKG
VG250 municipalities (all in `data/species/`).

## Data preparation

Every step is resumable: finished tiles and samples are skipped, so a command
can simply be started again after an interruption. Run all commands from the
project root (or after `pip install -e .`).

```bash
# 0. Manual downloads (see Data sources): biotope shapefiles -> data/BiotopeLandesweit/,
#    orchard tree survey -> ~/Downloads/Streuobsterhebung_Fernerkundung/

# 1. Statewide terrain model (~62 GB, ~4 h) and water network
python -m biotope_detection.data_setup.download_dgm1
python -m biotope_detection.data_setup.download_water

# 2. HAND and wetness index; --watch keeps up with a running DGM1 download
python -m biotope_detection.data_setup.derive_hydrology --watch

# 3. Download and process the training tiles. The selection and split used for
#    the results above is data/training_tiles.csv; with that file present this
#    only downloads the missing tiles (~230 MB of samples per tile):
python -m biotope_detection.data_setup.select_tiles --download
#    A new selection is built in rounds (delete or move the CSV first):
#    python -m biotope_detection.data_setup.select_tiles --count 200
#    python -m biotope_detection.data_setup.select_tiles --extend --count 1000 \
#        --min-spacing 4 --per-region 30 --download

# 4. Parcels and small waters from ALKIS, then rebuild masks with small waters
python -m biotope_detection.data_setup.alkis_extras
python -m biotope_detection.data_setup.update_masks

# 5. Orchard labels from the tree survey (needs the parcels of step 4)
python -m biotope_detection.data_setup.orchards
```

A single area outside the selection (e.g. for testing) is prepared with
`python -m biotope_detection.data_setup.download_tiles --lonlat LON_MIN LAT_MIN LON_MAX LAT_MAX --out data/examples/<place>`.

**Result:** one folder per 1 km sample in `data/dataset/<name>/`, all images
5000 × 5000 px at 0.2 m with a `.pgw` world file:

| File | Content |
|---|---|
| `rgb.png` | Aerial image |
| `nir.png` | Near infrared (only for RGBI downloads) |
| `dem.png`, `hand.png`, `twi.png`, `veg.png` | Terrain channels, 8 bit; value ranges in `channels.json` |
| `mask_landuse.png` | ALKIS land use with border zones (source ids, `classes.csv`) |
| `mask_biotope.png` | LUBW biotope groups (source ids) |
| `mask.png` | Training labels (`labels.csv`) |
| `channels.json` | Channel scaling; written last, marks the sample as complete |

Training reads `mask.png` and applies, in this order, the vineyard rule, the
orchard labels (`data/orchard_labels/masks/`) and the hand labels
(`data/manual_labels/masks/`). The original masks are never changed.

## Training locally

```bash
# Default: ResNet34, RGB + TWI + vegetation height, 30 epochs
python -m biotope_detection.training.train --name baseline

# Continue an interrupted run
python -m biotope_detection.training.train --resume runs/<run>/checkpoints/last.pt

# Fine-tune with the partial-label loss
python -m biotope_detection.training.train --name partial05 \
    --init runs/<run>/checkpoints/best.pt --partial-weight 0.5 \
    --epochs 5 --lr 3e-5 --warmup-epochs 0.2

# Other encoder or channels
python -m biotope_detection.training.train --encoder tu-convnext_tiny --lr 2e-4 --weight-decay 0.05
python -m biotope_detection.training.train --channels red,green,blue,nir,dem,hand,twi,veg --blank ""
```

Useful options: `--workers` (loader processes, ~0.6 GB RAM each),
`--batch-size`, `--epoch-crops` (crops per epoch; default covers the training
area once), `--balance-power`. A run writes to `runs/<timestamp>_<name>/`:
`train.log`, `config.json`, `steps.csv`, `epochs.csv`, `classes.csv`,
confusion matrices, plots (redrawn every epoch) and checkpoints (`last.pt`,
`best.pt`, every 10th epoch).

**Evaluation and analysis:**

```bash
python -m biotope_detection.evaluation.evaluate runs/<run>/checkpoints/best.pt --split test
python -m biotope_detection.evaluation.channel_importance runs/<run>/checkpoints/best.pt
python -m biotope_detection.evaluation.logit_bias runs/<run>/checkpoints/best.pt
python -m biotope_detection.training.plot_runs runs/<run1> runs/<run2>
```

## Running the model locally

**Viewer** (interactive map, predictions, statistics, hand labelling):

```bash
python -m biotope_detection.viewer.app            # then open http://localhost:8000
python -m biotope_detection.viewer.app --device cpu --port 8001
```

The viewer lists every `runs/*/checkpoints/best.pt` and all prepared areas.
Predictions run in the background (~10–15 s per 2 km area on the GPU) and are
cached in `output/viewer_cache/`. The page offers the biotope bias, test-time
augmentation, clean-up (smoothing, minimum patch size, outline
simplification), per-area metrics, the expected species at a click and
drawing of hand labels.

**Command line prediction** of whole samples (writes label PNGs, overlays and
metrics):

```bash
python -m biotope_detection.inference.predict \
    runs/20261105_194022_rgb_twi_veg/checkpoints/best.pt \
    data/examples/leonberg/dataset/dop20rgbi_32_{499,500}_{5402,5403}_1_bw_2025 \
    --out output/leonberg --biotope-bias 1.0 --tta
```

Any area works once it is prepared with `download_tiles.py` (step 3 of data
preparation). The recommended model is `20261105_194022_rgb_twi_veg`.

## Project structure

```
biotope_detection/
├── annotations.py        class table, training labels, mask construction
├── manual_labels.py      hand label storage (viewer -> training)
├── grid.py               2 km tile grid and world file helpers
├── paths.py              all default paths
├── model.py              U-Net construction and checkpoint loading
├── data_setup/           everything before training
│   ├── download_dgm1.py      statewide terrain model
│   ├── download_water.py     water network
│   ├── derive_hydrology.py   HAND and wetness index
│   ├── select_tiles.py       tile selection, split, download pipeline
│   ├── download_tiles.py     aerial images, cadastre -> samples
│   ├── channels.py           terrain channels per sample
│   ├── alkis_extras.py       parcels and small waters
│   ├── update_masks.py       rebuild masks after label changes
│   └── orchards.py           orchard labels from the tree survey
├── training/
│   ├── dataset.py            balanced crop stream, augmentation, validation crops
│   ├── losses.py             cross-entropy + Dice, partial-label loss
│   ├── train.py              training loop, logging, checkpoints
│   └── plot_runs.py          curves, per-class and confusion plots
├── evaluation/
│   ├── metrics.py            confusion matrix and IoU / F1
│   ├── evaluate.py           checkpoint on validation or test split
│   ├── channel_importance.py channel ablation
│   └── logit_bias.py         biotope bias study
├── inference/
│   ├── predict.py            whole-area prediction with context and blending
│   └── postprocess.py        clean-up of label maps
├── species/                  expected plants and animals per biotope type and site
└── viewer/                   FastAPI server and web page
```

Code style follows the Google Python Style Guide; check with
`ruff format --check . && ruff check .` (configuration in `pyproject.toml`).
