# Erosion Mapping – Iceland

Python and R workflows for routine, national-scale erosion monitoring in Iceland. The system trains a random forest model on GróLind field survey points, using Sentinel-1, Sentinel-2 and DEM-derived features retrieved from the Microsoft Planetary Computer (STAC), and applies it across Iceland to produce national erosion maps.

> **Status:** active development. Data are not included in this repository (see [Data](#data)).

---

## Pipeline overview

```
GróLind survey points
        │
        ▼
1. Imagery retrieval (STAC)      ──►  Sentinel-1, Sentinel-2
2. DEM derivatives (R)           ──►  slope, curvature, etc.
        │
        ▼
3. Patch extraction              ──►  S1 / S2 / DEM patches around survey points
4. Fusion to common grid         ──►  stacked training features
        │
        ▼
5. Model training                ──►  random forest with spatial blocking
        │
        ▼
6. National feature tiles        ──►  Iceland-wide feature tiles
7. Prediction                    ──►  per-tile erosion predictions
8. Final maps + masking          ──►  national erosion map
```

## Scripts

All scripts are in `scripts/`. Run them in roughly this order:

| Step | Script | Purpose |
|------|--------|---------|
| 1 | `Stac_request_sentinel1.py` | Query and download Sentinel-1 imagery from the Planetary Computer STAC API |
| 1 | `Stac_request_sentinel2.py` | Query and download Sentinel-2 imagery from the Planetary Computer STAC API |
| 2 | `Construct_dem_derivatives.r` | Derive terrain variables from the DEM (R) |
| 3 | `sentinel1_to_patches.py` | Extract Sentinel-1 patches around survey points |
| 3 | `sentinel2_to_patches.py` | Extract Sentinel-2 patches around survey points |
| 3 | `DEM_derivatives_to_patches.py` | Extract DEM-derivative patches around survey points |
| 4 | `S1_S2_DEM_fuse_to_common_grid.py` | Resample and stack S1, S2 and DEM features onto a common grid |
| 5 | `updated_modelling_script.py` | Train and evaluate the random forest with spatial block cross-validation |
| 6 | `Build_iceland_feature_tiles_stac.py` | Build national-scale feature tiles from STAC imagery |
| 7 | `predict_iceland_tiles_pc.py` | Apply the trained model to each national tile |
| 8 | `create_final_map_mask.py` | Create the mask applied to the final map *(TODO: describe what is masked, e.g. glaciers, water)* |
| 8 | `build_final_maps_pc.py` | Mosaic tile predictions into the national map |
| 8 | `build_final_maps_apply_mask.py` | Apply the mask to produce the final erosion map |

## Requirements

**Python** (TODO: confirm version, e.g. 3.11)
- `pystac-client`, `planetary-computer`
- `rasterio`, `rioxarray`, `xarray`, `numpy`, `geopandas`
- `scikit-learn`
- *(TODO: add others used in the scripts)*

**R**
- `terra` *(TODO: confirm packages used in `Construct_dem_derivatives.r`)*

## Data

Data are **not** stored in this repository.

| Dataset | Source | Notes |
|---------|--------|-------|
| GróLind survey points | Land og skógur | Training labels. *(TODO: access/sharing conditions)* |
| Sentinel-1 / Sentinel-2 | Microsoft Planetary Computer | Retrieved by the STAC scripts |
| DEM | *(TODO: e.g. ÍslandsDEM, Arctic DEM)* | Input to `Construct_dem_derivatives.r` |

File paths are currently set within each script. *(TODO: move to a shared config file.)*

## Method notes

- **Model:** random forest classifier/regressor *(TODO: which)*
- **Validation:** spatial block cross-validation to reduce optimistic accuracy from spatial autocorrelation
- **Outputs:** *(TODO: erosion classes or continuous score, resolution, CRS)*

## Contact

Jay Philip – Land og skógur
