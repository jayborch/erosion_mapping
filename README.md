# M1 — Iceland soil erosion severity model

This repo is **Model 1 (M1)** of the remote sensing monitoring system. Releases are tagged `M1-vX.Y`. Each tag marks the exact code that produced a given deployment model and its maps.

This pipeline maps soil erosion severity across Iceland as six ordinal classes, from 0 (no erosion) to 5 (very severe). It uses a Random Forest trained on GroLind field plots. The features are Sentinel-2 and Sentinel-1 data from Microsoft Planetary Computer plus DEM terrain derivatives. The outputs are country-wide 50 m maps: a hard class, a continuous erosion index, and ordinal-aware uncertainty layers (ordinal variance and the Haas & Hüllermeier 2026 ord-var aleatoric/epistemic split).

## Layout

```
pipeline/
  config.py                         every file path, in one place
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

**Python** (3.10+):

```bash
pip install -r requirements.txt
```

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

## Running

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

## Final outputs (`outputs/predictions/final_maps_rf6class/`)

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
