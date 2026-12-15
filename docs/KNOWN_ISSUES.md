# Known issues

These came up while tidying the repo. None of them have been changed in the code. The tidy-up only moved paths into `config.py`, renamed files and fixed comments. Items are ordered roughly by how much they could affect results.

## Missing piece

1. **There is no stage 07 script.** `08_train_rf_model.py` reads `outputs/training_tables/training_table.csv`. It expects these columns: `globalid`, `year`, `lat`, `lon`, `has_label`, `has_s2`, `rof_adal_s`, `n_valid_pixelobs_s2`, and the per-band patch means (`S2_B04_mean`, …, `elevation_mean`, `slope_mean`). No uploaded script builds that table from `outputs/fused/*.npz`. Add it as `pipeline/07_build_training_table.py` so the repo can reproduce the model from scratch.

## Could affect results

2. **The training and inference season windows differ.** Training uses Jul 15–Aug 14 (31 days, stages 01 and 02). Inference uses Jul 15–Sep 25 (72 days, stage 09). Later-season scenes bring senescence, so NDVI and reflectance can shift. This would make the inference features drift away from what the model was trained on. Either match the windows or note the choice in the paper.

3. **The SCL clear-pixel classes differ.** Training uses `[2,4,5,7]` and excludes water (stage 03). Inference uses `[2,4,5,6,7]` and includes water (stage 09). This is a deliberate choice, and the exclusion mask (12) removes water bodies afterwards. But pixels that SCL mislabels as water inside eligible land now go into the composite at inference time only.

4. **Changing `TEST_FRACTION` in stage 08 does not regenerate the locked test set.** The comment says a change makes the old CSV invalid. The reuse check only regenerates when locked IDs have disappeared, so the old set is reused without any warning. To be safe, save the fraction alongside the IDs and compare it on load.

5. **Stage 11 can pick up stale tiles.** `erosion_index_paths` and `entropy_paths` are added to their lists *before* the band-count check. A skipped tile is then filtered only with `os.path.exists`, so an output left over from an earlier run gets mosaicked. Add the path only after the tile has been written.

## Memory and robustness

6. **Stage 12 loads the whole 5 m habitat window into memory, then casts it to int64** (`src_data.astype(np.int64)`). At about 7.5 billion pixels, that is around 60 GB for the int64 copy alone. Processing in row bands of `10 × BLOCK_ROWS` would give the same result.

7. **The final checks in stage 11 also read whole rasters.** `build_mosaic_geotiff` calls `check.read(1)` on each finished country-wide mosaic, which goes against the script's promise of bounded memory. Use windowed statistics or sample the mosaic instead.

8. **`00b_dem_derivatives.R` deletes every non-`.tif` file** in `outputs_dem_10m/` at the end, not just the SAGA intermediates. Anything else saved in that folder is lost.

## Cosmetic

9. Stage 08 hardcodes the counts "686 / 178 / 864" in print statements and comments. These go wrong whenever the data changes, so use `len(df)` and `len(df_test)`.
10. Stage 08 still says "35 km" in the CONFIG note and the block-map comment, but `BLOCK_SIZE_M = 36000`.
11. Stage 08 draws per-class reliability diagrams twice: the publication version and an older 150 dpi version.
12. `entropy_mosaic.tif` actually holds ordinal variance. Renaming it to `ordinal_variance_mosaic.tif` means updating stages 11 and 13 together.
13. Stages 01 and 02 use `datetime.utcnow()`, which is deprecated from Python 3.12. Use `datetime.now(timezone.utc)`, as stage 09 already does.
