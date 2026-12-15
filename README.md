# M1 — Iceland soil erosion severity model

This repo is **Model 1 (M1)** of the remote sensing monitoring system. Releases are tagged `M1-vX.Y`. Each tag marks the exact code that produced a given deployment model and its maps.

This pipeline maps soil erosion severity across Iceland as six ordinal classes, from 0 (no erosion) to 5 (very severe). It uses a Random Forest trained on GroLind field plots. The features are Sentinel-2 and Sentinel-1 data from Microsoft Planetary Computer plus DEM terrain derivatives. The outputs are country-wide 50 m maps: a hard class, a continuous erosion index, and ordinal-aware uncertainty layers (ordinal variance and the Haas & Hüllermeier 2026 ord-var aleatoric/epistemic split).

## Annual use: one command

```powershell
py run_m1.py --year 2026
```

This builds the 2026 map (stages 09–13) with the frozen model in `models/M1-v1.0/`. The run:

- checks the model's fingerprint first, and runs nothing if the file has changed;
- stops at the first stage that fails, and prints the exact command to resume, e.g. `py run_m1.py --year 2026 --from 11`;
- records every attempt in `outputs/predictions/2026/run_info.json`: model version and fingerprint, git tag, package versions and timings.

Retraining is a separate, deliberate step. Do it only when there are new field labels or a method change:

```powershell
py run_m1.py --retrain        # stages 00a–08; new model goes to outputs/model/, NOT used for maps
```

To deploy a retrained model, give it a new folder, `models/M1-v2.0/`, with its own manifest. Then set `MODEL_VERSION` in `pipeline/config.py` and tag the commit `M1-v2.0`. The old model folder stays, so earlier maps can always be reproduced.

Add `--dry-run` to see which stages would run without running them.

## Layout

```
run_m1.py                           one-command runner (annual map / retrain)
models/
  M1-v1.0/                          frozen deployment model + manifest (sha256, versions, metrics)
pipeline/
  config.py                         every file path, the map YEAR and MODEL_VERSION
  00a_fetch_iceland_boundary.py     Natural Earth coastline -> data/iceland_boundary.geojson
  00b_dem_derivatives.R              5 m DEM -> 10 m + slope/aspect/curvature/flowacc/TWI (SAGA)
  --- training features (per GroLind point) ---
  01_stac_request_sentinel2.py      raw S2 L2A cubes, 5x5 @ 10 m, Jul 15-Aug 14
  02_stac_request_sentinel1.py      raw S1 RTC cubes, best relative-orbit group
  03_sentinel2_to_patches.py        SCL-masked median composite + NDVI/SAVI/BSI/NDMI
  04_sentinel1_to_patches.py        VV/VH dB, VV/VH ratio, RVI medians
  05_dem_to_patches.py              5x5 terrain patches (+ aspect sin/cos)
  06_fuse_patches.py                S2 + S1 + DEM onto a common EPSG:3057 grid
  07_build_training_table.py        collapse fused patches -> one row per point/year (training_table.csv)
  08_train_rf_model.py              spatial-block CV, tuning, calibration, test, deployment model
  --- wall-to-wall inference ---
  09_build_inference_tiles_pc.py    20 km feature tiles @ 50 m for all of Iceland
  10_predict_tiles.py               class, probabilities, ord-var uncertainty per tile
  11_build_final_maps.py            dedup tiles, erosion index + ordinal variance, mosaics
  12_build_exclusion_mask.py        habitat-based exclusion mask + data-validity layer
  13_apply_exclusion_mask.py        masked copies of all final maps
docs/
  KNOWN_ISSUES.md                   things noticed during the tidy-up, not yet fixed
```

The scripts run in numeric order. Stages 00–08 build the model and stages 09–13 apply it. The two 00 steps are one-time setup and can run in either order. Steps 09 onward need only the setup outputs and the deployment model (08).

## Setup

**Python** (3.10+), ideally in a virtual environment:

```bash
pip install -r requirements.txt
```

scikit-learn, joblib and numpy are pinned to the versions the frozen model was trained with. A `.joblib` model may not load under other versions.

**R**: the packages `terra` and `RSAGA`, plus a local SAGA GIS install (tested with 9.11.1).

**Paths**: data and outputs stay outside git. Tell the pipeline where they are once per machine:

```powershell
# Windows - then open a new terminal
setx EROSION_PROJECT_ROOT "C:\Users\<you>\Desktop\erosion mapping2"
```

For the R script, put the same root plus SAGA's location in `~/.Renviron`:

```
EROSION_PROJECT_ROOT=C:/Users/<you>/Desktop/erosion mapping2
SAGA_PATH=C:/Users/<you>/Desktop/utilities/saga-9.11.1_msw/saga-9.11.1_msw
```

If `EROSION_PROJECT_ROOT` is unset, the Python side uses the repo folder itself. To see every resolved path and which inputs are missing, run:

```bash
python pipeline/config.py
```

### Expected inputs under the project root

```
data/GroLind_punktar.shp            field points (reiturgerd == "s21" used), label rof_adal_s
data/iceland_boundary.geojson       coastline (made by 00a) for tile filtering + figures
data/projected_DEM.tif              5 m DEM, EPSG:3057
data/NI_VG25r_3.utg/ni_vg25r_3utg.tif (+ .vat.dbf)   habitat map for exclusion mask
```

## Running stages by hand

`run_m1.py` does this for you. Running a stage by hand is useful when you're debugging one of them.

```bash
python pipeline/00a_fetch_iceland_boundary.py   # one-time, needs internet
Rscript pipeline/00b_dem_derivatives.R
python pipeline/01_stac_request_sentinel2.py     # resumable - rerun to retry failures
python pipeline/02_stac_request_sentinel1.py     # resumable
python pipeline/03_sentinel2_to_patches.py
python pipeline/04_sentinel1_to_patches.py
python pipeline/05_dem_to_patches.py
python pipeline/06_fuse_patches.py
python pipeline/07_build_training_table.py
python pipeline/08_train_rf_model.py
python pipeline/09_build_inference_tiles_pc.py   # resumable, long-running
python pipeline/10_predict_tiles.py
python pipeline/11_build_final_maps.py
python pipeline/12_build_exclusion_mask.py       # check the printed habitat codes before trusting it
python pipeline/13_apply_exclusion_mask.py
```

## Making a map for a different year

`py run_m1.py --year <YEAR>` is the easiest way. Stages 09–13 read the year from `YEAR` in `pipeline/config.py`; the default is 2025. When running stages by hand, either edit that line or override it for one PowerShell session:

```powershell
$env:EROSION_YEAR = "2023"
python pipeline\09_build_inference_tiles_pc.py
python pipeline\10_predict_tiles.py
python pipeline\11_build_final_maps.py
python pipeline\12_build_exclusion_mask.py
python pipeline\13_apply_exclusion_mask.py
```

Each year writes to its own folders, `outputs/pc_inference_tiles/<YEAR>/` and `outputs/predictions/<YEAR>/`. Years never overwrite each other, and stage 09's resume log is kept per year. The same frozen model (`models/M1-v1.0/`) and the static DEM and habitat layers are reused, so nothing before stage 09 needs rerunning.

Things to keep in mind:
- **Model transfer.** Years inside the span of the GroLind survey years the model was trained on are the easiest to defend. Years well outside it rely on the model transferring through time.
- **Data coverage.** Early Sentinel-2 years have fewer scenes per summer. Check stage 09's `_run_log.csv` for `no_data` tiles and low scene counts.
- **Processing changes.** The Sentinel-2 processing-baseline offset (introduced in 2022) is already corrected scene by scene in stage 09, so pre- and post-2022 maps are on the same reflectance scale.

## Final outputs (`outputs/predictions/<YEAR>/final_maps_rf6class/`)

| File | Contents |
|---|---|
| `class_mosaic[_masked].tif` | predicted class 0–5 (uint8, nodata 255) |
| `erosion_index_mosaic[_masked].tif` | Σ i·P(i), continuous 0–5 |
| `entropy_mosaic[_masked].tif` | **ordinal variance** Σ P(i)(i − index)², class², max 6.25 (the filename is historical) |
| `total_uncertainty_ordvar_mosaic[_masked].tif` | ord-var total uncertainty, 0–1.25 |
| `aleatoric_ordvar_mosaic[_masked].tif` | irreducible part |
| `epistemic_ordvar_mosaic[_masked].tif` | reducible part (tree disagreement) |
| `exclusion_mask.tif` | 1 = ocean / water / urban / roads / glacier |
| `data_validity_mosaic.tif` | 0 ocean, 1 ineligible land cover, 2 valid, 3 data gap |

## Key references

- Fernández et al. (2023), *Remote Sensing* 15(2):482 — the 8-feature set and SCL classes
- Haas & Hüllermeier (2026), *Machine Learning* 115(3) — ord-var uncertainty decomposition
