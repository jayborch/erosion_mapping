"""
build_exclusion_mask.py — build a habitat-based exclusion mask (water,
cities, roads, glaciers, etc.) AND a companion data-validity layer, both
matching the final maps' grid exactly.

Produces exclusion_mask.tif and data_validity_mosaic.tif ONLY. Does NOT
apply the mask to class_mosaic/erosion_index/entropy - that's a separate
script (apply_exclusion_mask.py).

TWO OUTPUTS produced:

  1. exclusion_mask.tif — binary 0/1: 1 = exclude (ocean OR ineligible
     land cover), 0 = include.

  2. data_validity_mosaic.tif — a single-band categorical layer, derived
     from FOUR rules, checked in this priority order:

        1. Habitat raster has NO real classification here (ocean/NA)
             -> 0 = ocean
             (checked FIRST/highest priority - this is a geography fact
             from the source landcover data, and must override even a
             spurious model prediction. Wall-to-wall extraction treats
             water as a "clear" SCL class deliberately, so a coastal
             tile CAN produce a real, meaningless prediction directly
             over water - ocean status must win over that.)
        2. Pixel matches an EXPLICIT exclusion code in the attribute
           table (water/cities/roads/glaciers as actually CLASSIFIED
           land, not NA), and rule 1 didn't already catch it
             -> 1 = ineligible land cover
        3. class_mosaic.tif has a real prediction at this pixel (not
           CLASS_NODATA), and rules 1-2 didn't already catch it
             -> 2 = valid prediction
        4. Everything else - eligible land, but no prediction
             -> 3 = missing data (cloud/snow/SCL contamination gap)

STAGES, run in order:
  1. DIAGNOSTIC: reads the .dbf attribute table and prints it in full,
     plus a specific check on the requested exclusion codes, plus a
     keyword search for both "unclassified" AND "sea/water" rows (the
     latter matters because a legitimate classified "sea" category is a
     REAL attribute row, not the same thing as raster NA).
  2. BUILD EXCLUSION MASK: reads the habitat raster in a single window
     matched exactly to the reference grid's footprint, computes the
     landcover-exclusion and ocean/NA binary layers at native 5m
     resolution, then downsamples to 50m via a plain numpy block-max
     reduction. The union of the two 50m layers is exclusion_mask.tif.

     WHY NOT rasterio.warp.reproject() for the downsample: the habitat
     raster is ~102,928 x 72,798 px (~7.5 BILLION pixels). Passing that
     directly into reproject() as an in-memory ndarray was silently
     producing a badly wrong result - 44.6% of 5m pixels were correctly
     flagged ocean/NA, but only ~12% of the reprojected 50m output was -
     a ~4x discrepancy with no error raised. GDAL's array-based warp
     path isn't built for rasters anywhere near this size. Since both
     rasters are already the SAME CRS (EPSG:3057) and the resolution
     ratio is a clean 10:1 (5m -> 50m), this version instead does a
     windowed, file-backed read (rasterio handles that at any raster
     size just fine) followed by a pure-numpy block-max downsample -
     GDAL's warp engine is never invoked for this step at all.
  3. BUILD DATA-VALIDITY LAYER: applies the four rules above, then
     reports a completeness statistic scoped to eligible land only.

Outputs:
  exclusion_mask.tif        - single band uint8, 1=exclude, 0=include
  data_validity_mosaic.tif  - single band uint8, codes 0-3 (see above),
                               with an embedded colormap and a companion
                               data_validity_mosaic_legend.csv
"""

import os
import csv
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

# --------------------------------------------------
# CONFIG - adjust these paths to your actual file layout
# --------------------------------------------------

HABITAT_RASTER_PATH = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\data\NI_VG25r_3.utg\ni_vg25r_3utg.tif"
HABITAT_DBF_PATH = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\data\NI_VG25r_3.utg\ni_vg25r_3utg.tif.vat.dbf"

# Reference grid to match - the UNMASKED class mosaic specifically. This
# is also Stage 3's direct source of truth for "did the model produce a
# prediction here" - its own CLASS_NODATA pattern is used as-is.
REFERENCE_GRID_PATH = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\predictions\final_maps_rf6class\class_mosaic.tif"

FINAL_MAPS_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\predictions\final_maps_rf6class"
OUT_PATH = os.path.join(FINAL_MAPS_DIR, "exclusion_mask.tif")
STATUS_OUT_PATH = os.path.join(FINAL_MAPS_DIR, "data_validity_mosaic.tif")
STATUS_LEGEND_PATH = os.path.join(FINAL_MAPS_DIR, "data_validity_mosaic_legend.csv")

VALUE_COLUMN = "Value_1"    # column in the .dbf holding the raster's integer code
EXCLUSION_VALUES = [150, 176, 175, 98, 108, 99]

# Must match predict_iceland_tiles_pc.py / build_final_maps_pc.py's
# CLASS_NODATA - this is the direct signal for "no prediction here".
CLASS_NODATA = 255

# Data-validity codes.
STATUS_OCEAN = 0                  # no real habitat classification here (NA)
STATUS_INELIGIBLE_LANDCOVER = 1   # explicit exclusion code: water/cities/roads/glaciers, as CLASSIFIED land (not NA)
STATUS_VALID = 2                  # eligible land AND a real model prediction
STATUS_DATA_GAP = 3               # eligible land, but no prediction (gap)

STATUS_LABELS = {
    STATUS_OCEAN: "Ocean (no real classification in the habitat source raster)",
    STATUS_INELIGIBLE_LANDCOVER: "Ineligible land cover (explicit exclusion code: water/cities/roads/glaciers)",
    STATUS_VALID: "Valid prediction (eligible land, model produced a prediction)",
    STATUS_DATA_GAP: "Missing data (eligible land, but no prediction - cloud/snow/SCL contamination gap)",
}

STATUS_COLORMAP = {
    STATUS_OCEAN: (70, 130, 180, 255),                  # blue
    STATUS_INELIGIBLE_LANDCOVER: (230, 159, 0, 255),    # orange
    STATUS_VALID: (34, 139, 34, 255),                   # green
    STATUS_DATA_GAP: (160, 160, 160, 255),               # gray
}

# --------------------------------------------------
# STAGE 1: DIAGNOSTIC
# --------------------------------------------------

def load_dbf(path):
    try:
        from dbfread import DBF
    except ImportError:
        raise ImportError(
            "This script needs the 'dbfread' package to read the .dbf "
            "attribute table. Install it with: pip install dbfread"
        )
    table = DBF(path, load=True, encoding="latin1", char_decode_errors="replace")
    return pd.DataFrame(iter(table))


print(f"Reading attribute table: {HABITAT_DBF_PATH}")
attr_df = load_dbf(HABITAT_DBF_PATH)

print(f"\nColumns found: {list(attr_df.columns)}")
print(f"\nFull attribute table ({len(attr_df)} rows):")
with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 200):
    print(attr_df)

if VALUE_COLUMN not in attr_df.columns:
    raise ValueError(
        f"'{VALUE_COLUMN}' not found in the attribute table. Available "
        f"columns: {list(attr_df.columns)} - update VALUE_COLUMN above "
        f"to match, then rerun."
    )

# dbfread parses numeric DBF fields as Python Decimal by default, not a
# plain int/float - left as-is, a set of Decimals compared against a
# numpy integer raster array can silently mismatch depending on how
# numpy casts the comparison. Force a clean int64 column right away so
# every later comparison (exclusion codes AND the NA/ocean check) is
# unambiguous integer-vs-integer.
try:
    attr_df[VALUE_COLUMN] = attr_df[VALUE_COLUMN].astype(np.int64)
except (TypeError, ValueError) as e:
    raise ValueError(
        f"Column '{VALUE_COLUMN}' contains values that don't cleanly "
        f"convert to integers ({e}) - inspect attr_df['{VALUE_COLUMN}'] "
        f"directly before proceeding; a mixed-type or blank-string entry "
        f"here would silently break every downstream code comparison."
    )

print(f"\n--- Requested exclusion codes (VERIFY THESE BEFORE TRUSTING THE MASK) ---")
exclusion_rows = attr_df[attr_df[VALUE_COLUMN].isin(EXCLUSION_VALUES)]
if len(exclusion_rows) == 0:
    raise ValueError(
        f"None of {EXCLUSION_VALUES} were found in column '{VALUE_COLUMN}' - "
        f"check the values and column name are correct before proceeding."
    )
with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 200):
    print(exclusion_rows)

missing_codes = set(EXCLUSION_VALUES) - set(attr_df[VALUE_COLUMN])
if missing_codes:
    print(f"\nWARNING: these requested codes were NOT found in the table "
          f"at all: {sorted(missing_codes)} - typo, or they don't exist "
          f"in this dataset? Proceeding with only the codes that were found.")

# The full set of codes the attribute table actually classifies - this
# is what "NA" is checked against: any raster pixel value NOT in this
# set is ocean, full stop, regardless of the raster's formal nodata tag
# (which may be unset, or set to a value the file doesn't actually use).
all_classified_codes = set(attr_df[VALUE_COLUMN].unique().tolist())
print(f"\n{len(all_classified_codes)} distinct classified codes found in "
      f"the attribute table - any pixel value NOT in this set will be "
      f"treated as ocean/NA, regardless of the raster's formal nodata tag.")

na_keywords = ["no data", "nodata", "unclassified", "missing", "óflokkað",
               "óskilgreint", "n/a", "unknown",
               # sea/water terms - a classified "open sea" category is a
               # REAL attribute-table row (not unclassified/NA at all),
               # so it needs its own keyword pass or it's invisible to
               # the search above.
               "sjó", "sjór", "sjávar", "haf", "hafflöt", "fjara", "fjöru",
               "leirur", "vatn", "sea", "ocean", "water"]
descriptive_cols = [c for c in attr_df.columns if c != VALUE_COLUMN]
if descriptive_cols:
    text_blob = attr_df[descriptive_cols].astype(str).apply(
        lambda row: " ".join(row.values).lower(), axis=1
    )
    na_like_rows = attr_df[text_blob.str.contains("|".join(na_keywords), na=False)]
    if len(na_like_rows) > 0:
        print(f"\n--- Rows matching 'unclassified' OR 'sea/water' keywords "
              f"(ALL of these ARE real classified codes with real "
              f"attribute rows - a 'sea/open water' category is NOT the "
              f"same thing as raster NA, but it should almost certainly "
              f"be in EXCLUSION_VALUES too. Check the rows below and add "
              f"any that are genuinely sea/ocean to EXCLUSION_VALUES "
              f"above) ---")
        with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 200):
            print(na_like_rows)
    else:
        print(f"\nNo obviously 'no data'/'unclassified'/'sea'-sounding rows "
              f"found in the descriptive columns.")

print("\n*** STOP AND CHECK the rows printed above actually describe water, "
      "cities, roads, glaciers etc. before trusting the outputs below. ***\n")

# --------------------------------------------------
# STAGE 2: BUILD THE EXCLUSION MASK
# --------------------------------------------------

print(f"Opening reference grid: {REFERENCE_GRID_PATH}")
with rasterio.open(REFERENCE_GRID_PATH) as ref:
    ref_crs = ref.crs
    ref_transform = ref.transform
    ref_width = ref.width
    ref_height = ref.height
    ref_bounds = ref.bounds
    class_data = ref.read(1)

print(f"Reference grid: {ref_width} x {ref_height} px, CRS={ref_crs}, "
      f"res={ref_transform.a}m, bounds={ref_bounds}")

print(f"\nOpening habitat raster: {HABITAT_RASTER_PATH}")
with rasterio.open(HABITAT_RASTER_PATH) as src:
    print(f"Habitat raster: {src.width} x {src.height} px, CRS={src.crs}, "
          f"res={src.transform.a}m, declared nodata={src.nodata}, "
          f"bounds={src.bounds}")

    src_nodata = src.nodata

    if src.crs != ref_crs:
        raise ValueError(
            f"Habitat raster CRS ({src.crs}) does not match the reference "
            f"grid CRS ({ref_crs}) - this script's fast block-decimation "
            f"path assumes they're identical (true for this project's "
            f"common ISN93/EPSG:3057 grid). If this ever legitimately "
            f"differs, this needs a proper CRS-aware reprojection step "
            f"instead - flag it rather than silently doing the wrong thing."
        )

    res_ratio_f = ref_transform.a / src.transform.a
    res_ratio = int(round(res_ratio_f))
    if abs(res_ratio_f - res_ratio) > 1e-6:
        raise ValueError(
            f"Reference grid resolution ({ref_transform.a}m) is not a "
            f"clean integer multiple of the habitat raster's resolution "
            f"({src.transform.a}m) (ratio={res_ratio_f}) - the block "
            f"decimation below assumes it is."
        )
    print(f"  Resolution ratio (reference:habitat) = {res_ratio}:1")

    # Where does the reference grid's upper-left corner land in the
    # habitat raster's own pixel grid? Same-CRS, so a plain affine
    # inversion is enough - no real reprojection needed.
    inv_transform = ~src.transform
    col_off_f, row_off_f = inv_transform * (ref_transform.c, ref_transform.f)
    col_off = int(round(col_off_f))
    row_off = int(round(row_off_f))
    if abs(col_off_f - col_off) > 0.1 or abs(row_off_f - row_off) > 0.1:
        print(f"  NOTE: grids are not pixel-perfectly co-registered "
              f"(off by ~{(col_off_f - col_off) * src.transform.a:.1f}m, "
              f"~{(row_off_f - row_off) * src.transform.a:.1f}m) - rounding "
              f"to the nearest habitat pixel, well within tolerance at "
              f"50m analysis resolution.")

    win_width = ref_width * res_ratio
    win_height = ref_height * res_ratio
    window = Window(col_off, row_off, win_width, win_height)
    fill_val = src_nodata if src_nodata is not None else 255
    print(f"  Reading habitat raster window: col_off={col_off}, "
          f"row_off={row_off}, width={win_width}, height={win_height} "
          f"(boundless - anything outside the raster's real extent reads "
          f"as {fill_val}, which correctly becomes ocean below)")

    src_data = src.read(1, window=window, boundless=True, fill_value=fill_val)

    landcover_5m = np.isin(src_data, EXCLUSION_VALUES).astype(np.uint8)

    # "NA" = any raster pixel value NOT in the attribute table's real
    # classified codes - clean integer-vs-integer comparison.
    classified_codes_arr = np.array(sorted(all_classified_codes), dtype=np.int64)
    src_data_i64 = src_data.astype(np.int64)
    na_5m = (~np.isin(src_data_i64, classified_codes_arr)).astype(np.uint8)
    if src_nodata is not None:
        na_5m = np.maximum(na_5m, (src_data_i64 == np.int64(src_nodata)).astype(np.uint8))

    n_landcover_5m = int(landcover_5m.sum())
    n_na_5m = int(na_5m.sum())
    print(f"\n5m pixels (within the reference grid's footprint): "
          f"{n_landcover_5m:,} explicit-exclusion-code "
          f"({100*n_landcover_5m/landcover_5m.size:.1f}%), "
          f"{n_na_5m:,} unclassified/NA "
          f"({100*n_na_5m/na_5m.size:.1f}%).")

    if n_na_5m > 0:
        na_values, na_counts = np.unique(src_data[na_5m == 1], return_counts=True)
        order = np.argsort(-na_counts)
        print(f"\n  Raw pixel values behind those {n_na_5m:,} NA/ocean 5m "
              f"pixels (top 15 by count):")
        for v, c in zip(na_values[order][:15], na_counts[order][:15]):
            print(f"    value={v!r:>10}  count={c:,}")

    currently_kept = (na_5m == 0) & (landcover_5m == 0)
    n_kept = int(currently_kept.sum())
    if n_kept > 0:
        kept_values, kept_counts = np.unique(src_data[currently_kept], return_counts=True)
        order2 = np.argsort(-kept_counts)
        desc_cols = [c for c in attr_df.columns if c != VALUE_COLUMN][:5]
        print(f"\n  Largest CLASSIFIED, NOT-YET-EXCLUDED codes by 5m pixel "
              f"count (top 15) - if any of these is obviously sea/open "
              f"water, its {VALUE_COLUMN} needs to be added to "
              f"EXCLUSION_VALUES:")
        for v, c in zip(kept_values[order2][:15], kept_counts[order2][:15]):
            rows = attr_df[attr_df[VALUE_COLUMN] == int(v)]
            desc = " | ".join(str(rows.iloc[0][col]) for col in desc_cols) if len(rows) > 0 else "(no matching row?)"
            print(f"    value={v:>6}  count={c:>12,}  {desc}")

    # Downsample 5m -> 50m via plain numpy block-max reduction - NOT
    # rasterio.warp.reproject(). See module docstring for why: this is
    # the actual fix for the 44.6%-at-5m-vs-11.9%-at-50m bug.
    def block_max_downsample(arr_2d, factor):
        h, w = arr_2d.shape
        return arr_2d.reshape(h // factor, factor, w // factor, factor).max(axis=(1, 3))

    landcover_50 = block_max_downsample(landcover_5m, res_ratio)
    nodata_50 = block_max_downsample(na_5m, res_ratio)

n_landcover_50 = int(landcover_50.sum())
n_ocean_50 = int(nodata_50.sum())
n_total = ref_width * ref_height
print(f"\n50m output cells: {n_landcover_50:,} ineligible-landcover "
      f"({100*n_landcover_50/n_total:.1f}%), {n_ocean_50:,} ocean/NA "
      f"({100*n_ocean_50/n_total:.1f}%).")

pct_na_5m = 100 * n_na_5m / na_5m.size
pct_ocean_50 = 100 * n_ocean_50 / n_total
print(f"\n  Sanity check: {pct_na_5m:.1f}% ocean/NA at 5m (source) vs "
      f"{pct_ocean_50:.1f}% ocean/NA at 50m (block-max downsample). "
      f"With this method these should be close - block-max over a "
      f"mostly-binary landscape can only ever push the 50m number UP "
      f"relative to 5m (any ocean pixel in a cell marks the whole cell "
      f"ocean), never down.")
if pct_ocean_50 < pct_na_5m - 1:
    print(f"  WARNING: 50m ocean% is LOWER than 5m ocean% - that should "
          f"be structurally impossible with block-max and points to a "
          f"bug in the window/offset math above, not the resampling "
          f"method itself.")

# exclusion_mask.tif - union of the two 50m layers.
exclusion_mask = ((landcover_50 == 1) | (nodata_50 == 1)).astype(np.uint8)

n_excluded_final = int(exclusion_mask.sum())
print(f"\nFinal exclusion mask: {n_excluded_final:,} / {n_total:,} cells "
      f"excluded ({100*n_excluded_final/n_total:.1f}%).")

profile = {
    "driver": "GTiff", "dtype": "uint8", "count": 1,
    "width": ref_width, "height": ref_height,
    "crs": ref_crs, "transform": ref_transform,
    "nodata": None, "compress": "lzw",
}

with rasterio.open(OUT_PATH, "w", **profile) as dst:
    dst.write(exclusion_mask, 1)
    dst.set_band_description(1, "exclusion_mask (1=exclude, 0=include)")

print(f"\nExclusion mask written to: {OUT_PATH}")

# --------------------------------------------------
# STAGE 3: BUILD THE DATA-VALIDITY LAYER - ocean checked FIRST
# --------------------------------------------------

print("\n" + "=" * 60)
print("STAGE 3: building data-validity layer")
print("=" * 60)

if class_data.shape != (ref_height, ref_width):
    raise ValueError(
        f"class_mosaic grid {class_data.shape} does not match the "
        f"reference grid ({ref_height}, {ref_width})."
    )

is_ocean = (nodata_50 == 1)                      # rule 1 - checked FIRST
is_landcover_excluded = (landcover_50 == 1)      # rule 2
has_prediction = (class_data != CLASS_NODATA)    # rule 3

data_status = np.select(
    condlist=[
        is_ocean,                 # rule 1 - highest priority, overrides
                                   # even a spurious prediction on water
        is_landcover_excluded,    # rule 2
        has_prediction,           # rule 3
    ],
    choicelist=[
        STATUS_OCEAN,
        STATUS_INELIGIBLE_LANDCOVER,
        STATUS_VALID,
    ],
    default=STATUS_DATA_GAP,      # rule 4 - eligible land, no prediction
).astype(np.uint8)

status_profile = profile.copy()
with rasterio.open(STATUS_OUT_PATH, "w", **status_profile) as dst:
    dst.write(data_status, 1)
    dst.set_band_description(1, "data_validity (0=ocean,1=ineligible_landcover,2=valid_prediction,3=missing_data)")
    dst.write_colormap(1, STATUS_COLORMAP)

with open(STATUS_LEGEND_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["code", "label"])
    for code, label in STATUS_LABELS.items():
        writer.writerow([code, label])

print(f"\nData-validity layer written to: {STATUS_OUT_PATH}")
print(f"Legend written to: {STATUS_LEGEND_PATH}")

# --------------------------------------------------
# COMPLETENESS SUMMARY - scoped to ELIGIBLE land only, not total grid area
# --------------------------------------------------

n_valid = int((data_status == STATUS_VALID).sum())
n_gap = int((data_status == STATUS_DATA_GAP).sum())
n_ineligible = int((data_status == STATUS_INELIGIBLE_LANDCOVER).sum())
n_ocean_final = int((data_status == STATUS_OCEAN).sum())
n_eligible = n_valid + n_gap

print("\n--- Data-validity breakdown (all cells) ---")
print(f"  Ocean:                     {n_ocean_final:>12,} ({100*n_ocean_final/n_total:5.1f}% of total grid)")
print(f"  Ineligible land cover:     {n_ineligible:>12,} ({100*n_ineligible/n_total:5.1f}% of total grid)")
print(f"  Valid prediction:          {n_valid:>12,} ({100*n_valid/n_total:5.1f}% of total grid)")
print(f"  Missing data (gap):        {n_gap:>12,} ({100*n_gap/n_total:5.1f}% of total grid)")

if n_eligible > 0:
    completeness_pct = 100 * n_valid / n_eligible
    print(f"\n--- Completeness over ELIGIBLE land only ---")
    print(f"  {n_valid:,} / {n_eligible:,} eligible-land cells have a valid "
          f"2025 prediction ({completeness_pct:.1f}% complete).")
    print(f"  The remaining {100 - completeness_pct:.1f}% is flagged as a "
          f"data gap - see {STATUS_OUT_PATH} for where.")

print("\nDONE.")