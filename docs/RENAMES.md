# Old → new filenames

Use `git mv old new` so that git keeps each file's history.

| Old | New |
|---|---|
| get_iceland_boundary.py | pipeline/00a_fetch_iceland_boundary.py |
| Construct_dem_derivatives.r | pipeline/00b_dem_derivatives.R |
| Stac_request_sentinel2.py | pipeline/01_stac_request_sentinel2.py |
| Stac_request_sentinel1.py | pipeline/02_stac_request_sentinel1.py |
| sentinel2_to_patches.py | pipeline/03_sentinel2_to_patches.py |
| sentinel1_to_patches.py | pipeline/04_sentinel1_to_patches.py |
| DEM_derivatives_to_patches.py | pipeline/05_dem_to_patches.py |
| S1_S2_DEM_fuse_to_common_grid.py | pipeline/06_fuse_patches.py |
| construct_training_samples_from_S1_S2_DEM_fused.py | pipeline/07_build_training_table.py |
| updated_modelling_script.py | pipeline/08_train_rf_model.py |
| Build_iceland_feature_tiles_stac.py | pipeline/09_build_inference_tiles_pc.py |
| predict_iceland_tiles_pc.py | pipeline/10_predict_tiles.py |
| build_final_maps_pc.py | pipeline/11_build_final_maps.py |
| create_final_map_mask.py | pipeline/12_build_exclusion_mask.py |
| build_final_maps_apply_mask.py | pipeline/13_apply_exclusion_mask.py |
