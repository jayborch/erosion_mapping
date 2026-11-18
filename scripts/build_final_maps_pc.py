"""
build_final_maps.py — final map assembly for the RF 6-class model.

Reads the per-tile class/probability rasters produced by
run_rf6class_inference_per_tile.py and produces SIX country-wide
outputs as physical mosaic GeoTIFFs (pure rasterio, row-chunked per
source tile so memory stays bounded regardless of total mosaic size):

  1. class_mosaic.tif              - predicted class (0-5, erosion severity)
  2. erosion_index_mosaic.tif      - continuous ordinal severity score:
                                        erosion_index = sum(i * P(class i))
                                      Expected-value trick for turning ordered
                                      class probabilities into one continuous
                                      surface, range 0-5 - a pixel split
                                      between two adjacent classes lands
                                      between them rather than being forced
                                      into a single hard bucket.
  3. entropy_mosaic.tif            - uncertainty measure: ORDINAL VARIANCE
                                      around the erosion_index expected value,
                                        var = sum(P_i * (i - erosion_index)^2)
                                      Unlike Shannon entropy (category-order-
                                      agnostic - a 50/50 split between classes
                                      0 and 5 scores identically to a 50/50
                                      split between classes 2 and 3), this
                                      measure respects the ordinal structure
                                      of erosion severity: probability mass
                                      spread across DISTANT classes produces
                                      higher uncertainty than the same mass
                                      spread across ADJACENT classes.
                                      Units: class^2 (NOT normalized to
                                      [0,1] - deliberately left in native
                                      units so this raster can be fed
                                      directly into a precision-weighted
                                      model, e.g. rINLA, where per-pixel
                                      observation precision ~ 1/variance,
                                      without an extra scale-recovery step).
                                      Max possible value is 6.25 (all mass
                                      split 50/50 between class 0 and class
                                      5); a confident single-class pixel is
                                      close to 0.
                                      For a human-readable "+/- N classes"
                                      display layer, take sqrt() of this
                                      raster at visualization time - that
                                      conversion is lossless and cheap to do
                                      downstream, whereas going the other
                                      direction (std stored -> variance
                                      needed for modelling) is not something
                                      we want to force onto every future
                                      annual raster.

  4. total_uncertainty_ordvar_mosaic.tif - ORDINAL-AWARE, ensemble-decomposed
                                      total uncertainty. Unlike (3) above,
                                      which is a single-pass statistic computed
                                      directly from the forest's AVERAGED
                                      probabilities, this is built from each
                                      individual TREE's own probability vector
                                      via the OCS (order-consistent split)
                                      binary reduction of Haas & Hullermeier
                                      (2026), "ord-var" measure. Computed
                                      per-tile by run_rf6class_inference_per_tile.py
                                      (streaming accumulation across trees -
                                      see that script's docstring) and simply
                                      mosaicked here, same as class/proba -
                                      no additional per-tile computation needed
                                      in this script for these three layers.
                                      Units: sum of K-1=5 binary variance
                                      terms, each in [0, 0.25] -> range
                                      [0, 1.25]. NOT directly comparable in
                                      scale to (3)'s class^2 units.
  5. aleatoric_ordvar_mosaic.tif   - the irreducible component of (4): genuine,
                                      well-evidenced ordinal ambiguity (e.g. a
                                      pixel where trees consistently agree on
                                      a split between adjacent classes).
  6. epistemic_ordvar_mosaic.tif   - the reducible component of (4): uncertainty
                                      arising from tree-to-tree DISAGREEMENT
                                      (e.g. sparse/unrepresentative training
                                      coverage near this pixel), distinct from
                                      genuine ordinal ambiguity. total = aleatoric
                                      + epistemic (up to float roundoff, already
                                      clipped at >=0 upstream).

DEDUPLICATION: kept as a defensive step regardless of tile source - any
pipeline that can be rerun/resumed can produce duplicate exports under
different filenames. Tiles are grouped by spatial footprint first (cheap
- metadata only), then confirmed duplicates within a footprint group are
identified by an actual pixel-sample comparison before being dropped -
this guards against silently discarding a legitimately different tile
that happens to share the same extent (e.g. a genuine overlap by design,
not a rerun artifact). Dedup is performed once, on the _proba.tif tiles,
and the resulting deduped tile-base set is then used to filter ALL SIX
output types below, so every mosaic is built from an identical, consistent
set of tiles.
"""

import os
import glob
import numpy as np
import rasterio
from rasterio.windows import Window
import rasterio.transform

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

PREDICTION_TILES_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\predictions\prediction_tiles_rf6class"
FINAL_TILES_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\predictions\final_tiles_rf6class"
FINAL_MAPS_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\predictions\final_maps_rf6class"

BLOCK_ROWS = 512
FLOAT_NODATA = -9999.0
PROBA_NODATA = -9999.0        # must match run_rf6class_inference_per_tile.py's PROBA_NODATA
CLASS_NODATA = 255            # must match run_rf6class_inference_per_tile.py's CLASS_NODATA
UNCERTAINTY_NODATA = -9999.0  # must match run_rf6class_inference_per_tile.py's UNCERTAINTY_NODATA
N_CLASSES = 6
# Max possible ordinal variance: mass split 50/50 between class 0 and
# class (N_CLASSES-1) -> 0.5*(0-2.5)^2 + 0.5*(5-2.5)^2 = 6.25. Kept here
# only as a documented reference point, NOT used to normalize output.
MAX_ORDINAL_VARIANCE_REFERENCE = 0.5 * ((N_CLASSES - 1) / 2) ** 2 * 2
# Max possible total ord-var uncertainty: (N_CLASSES-1) splits x 0.25
# ceiling per split (a Bernoulli variance q(1-q) maxes at 0.25 when
# q=0.5) -> 5 * 0.25 = 1.25. Also a documented reference point only.
MAX_ORDVAR_TOTAL_REFERENCE = (N_CLASSES - 1) * 0.25

# Whether the new ord-var uncertainty tiles exist to be mosaicked -
# these come from a version of run_rf6class_inference_per_tile.py with
# WRITE_UNCERTAINTY=True. Set False if you only have class/proba tiles
# (e.g. an older or WRITE_UNCERTAINTY=False run) and want to skip
# mosaicking layers 4-6 without this script erroring on missing files.
INCLUDE_ORDVAR_UNCERTAINTY_MAPS = True

os.makedirs(FINAL_TILES_DIR, exist_ok=True)
os.makedirs(FINAL_MAPS_DIR, exist_ok=True)

# --------------------------------------------------
# FIND TILE PAIRS
# --------------------------------------------------

all_proba_paths = sorted(glob.glob(os.path.join(PREDICTION_TILES_DIR, "*_proba.tif")))
print(f"Found {len(all_proba_paths)} probability tiles in {PREDICTION_TILES_DIR}")

if len(all_proba_paths) == 0:
    raise RuntimeError(f"No *_proba.tif files found in {PREDICTION_TILES_DIR}. "
                        f"Run run_rf6class_inference_per_tile.py first.")

# --------------------------------------------------
# DEDUPLICATE (see module docstring for rationale)
# --------------------------------------------------

def get_footprint_key(path):
    with rasterio.open(path) as src:
        bounds = tuple(round(b, 3) for b in src.bounds)
        return (str(src.crs), bounds, src.width, src.height)


def sample_matches(path_a, path_b, window_size=200):
    with rasterio.open(path_a) as src_a, rasterio.open(path_b) as src_b:
        w = Window(0, 0, min(window_size, src_a.width), min(window_size, src_a.height))
        sample_a = src_a.read(window=w)
        sample_b = src_b.read(window=w)
        return np.array_equal(sample_a, sample_b) or np.allclose(
            sample_a, sample_b, equal_nan=True
        )


footprint_groups = {}
for path in all_proba_paths:
    key = get_footprint_key(path)
    footprint_groups.setdefault(key, []).append(path)

proba_paths = []
duplicates_dropped = []

for key, group in footprint_groups.items():
    if len(group) == 1:
        proba_paths.append(group[0])
        continue

    kept = [group[0]]
    for candidate in group[1:]:
        if sample_matches(group[0], candidate):
            duplicates_dropped.append(candidate)
        else:
            kept.append(candidate)
    proba_paths.extend(kept)

proba_paths = sorted(proba_paths)

if duplicates_dropped:
    print(f"\nDropped {len(duplicates_dropped)} duplicate tile(s) "
          f"(same footprint AND matching pixel sample):")
    for d in duplicates_dropped:
        print(f"  - {os.path.basename(d)}")
else:
    print("\nNo duplicate tiles detected.")

print(f"\nProceeding with {len(proba_paths)} tiles after dedup "
      f"(was {len(all_proba_paths)} before).")

deduped_tile_bases = {os.path.basename(p).replace("_proba.tif", "") for p in proba_paths}

# --------------------------------------------------
# PER-TILE: COMPUTE EROSION INDEX + ORDINAL VARIANCE
# (the ord-var total/aleatoric/epistemic layers need NO per-tile
# computation here - they were already computed per-pixel by
# run_rf6class_inference_per_tile.py and just need mosaicking below)
# --------------------------------------------------

erosion_index_paths = []
entropy_paths = []  # filename/variable naming kept as "entropy" for
                     # pipeline continuity; content is now ordinal
                     # variance, not Shannon entropy (see docstring)

for tile_idx, proba_path in enumerate(proba_paths):
    tile_base = os.path.basename(proba_path).replace("_proba.tif", "")
    print(f"\n[{tile_idx + 1}/{len(proba_paths)}] {tile_base}")

    erosion_index_path = os.path.join(FINAL_TILES_DIR, f"{tile_base}_erosion_index.tif")
    entropy_path = os.path.join(FINAL_TILES_DIR, f"{tile_base}_entropy.tif")
    erosion_index_paths.append(erosion_index_path)
    entropy_paths.append(entropy_path)

    with rasterio.open(proba_path) as src:
        if src.count != N_CLASSES:
            print(f"  WARNING: expected {N_CLASSES} probability bands, found "
                  f"{src.count}. Skipping this tile.")
            continue

        profile_out = src.profile.copy()
        profile_out.update(count=1, dtype="float32", nodata=FLOAT_NODATA, compress="lzw")

        with rasterio.open(erosion_index_path, "w", **profile_out) as dst_index, \
             rasterio.open(entropy_path, "w", **profile_out) as dst_variance:

            n_rows = src.height
            for row_start in range(0, n_rows, BLOCK_ROWS):
                row_count = min(BLOCK_ROWS, n_rows - row_start)
                window = Window(0, row_start, src.width, row_count)

                proba_block = src.read(window=window)  # (N_CLASSES, rows, cols)

                valid_mask = (proba_block[0] != PROBA_NODATA)

                # erosion index: expected value under the ordinal class
                # labels, sum(i * P(class i)) for i = 0..N_CLASSES-1
                erosion_index = np.zeros_like(proba_block[0], dtype=np.float32)
                for class_idx in range(N_CLASSES):
                    erosion_index += class_idx * proba_block[class_idx]

                # ordinal variance: sum(P_i * (i - erosion_index)^2).
                # Deliberately NOT normalized - left in native class^2
                # units for direct use as a precision-weighting input
                # downstream (e.g. rINLA), where per-pixel precision
                # ~ 1/variance. See module docstring for the full
                # rationale and the entropy-vs-ordinal-variance
                # distinction.
                ordinal_variance = np.zeros_like(proba_block[0], dtype=np.float32)
                for class_idx in range(N_CLASSES):
                    ordinal_variance += proba_block[class_idx] * (class_idx - erosion_index) ** 2

                erosion_index = np.where(valid_mask, erosion_index, FLOAT_NODATA).astype(np.float32)
                ordinal_variance = np.where(valid_mask, ordinal_variance, FLOAT_NODATA).astype(np.float32)

                dst_index.write(erosion_index, 1, window=window)
                dst_variance.write(ordinal_variance, 1, window=window)

        with rasterio.open(erosion_index_path) as chk_idx, rasterio.open(entropy_path) as chk_var:
            idx_data = chk_idx.read(1)
            var_data = chk_var.read(1)
            valid = idx_data != FLOAT_NODATA
            if valid.sum() > 0:
                print(f"  erosion_index:    mean={idx_data[valid].mean():.3f}, "
                      f"range=[{idx_data[valid].min():.3f}, {idx_data[valid].max():.3f}]")
                print(f"  ordinal_variance: mean={var_data[valid].mean():.3f}, "
                      f"range=[{var_data[valid].min():.3f}, {var_data[valid].max():.3f}] "
                      f"(class^2, max possible {MAX_ORDINAL_VARIANCE_REFERENCE:.2f})")
            else:
                print(f"  (no valid pixels in this tile)")

# --------------------------------------------------
# BUILD MOSAIC GEOTIFFS (pure rasterio, row-chunked per source tile so
# memory stays bounded regardless of total mosaic size)
# --------------------------------------------------

def build_mosaic_geotiff(tile_paths, output_path, label, dtype, nodata):
    print(f"\nBuilding {label} mosaic from {len(tile_paths)} tiles...")

    if len(tile_paths) == 0:
        print(f"  No tiles to mosaic for {label} - skipping.")
        return

    metas = []
    for p in tile_paths:
        with rasterio.open(p) as src:
            metas.append({
                "path": p,
                "crs": src.crs,
                "transform": src.transform,
                "width": src.width,
                "height": src.height,
                "bounds": src.bounds,
            })

    crs = metas[0]["crs"]
    res_x = metas[0]["transform"].a
    res_y = metas[0]["transform"].e

    lefts = [m["bounds"].left for m in metas]
    rights = [m["bounds"].right for m in metas]
    bottoms = [m["bounds"].bottom for m in metas]
    tops = [m["bounds"].top for m in metas]

    out_left, out_right = min(lefts), max(rights)
    out_bottom, out_top = min(bottoms), max(tops)

    out_width = int(round((out_right - out_left) / res_x))
    out_height = int(round((out_top - out_bottom) / abs(res_y)))
    out_transform = rasterio.transform.from_origin(out_left, out_top, res_x, abs(res_y))

    print(f"  Union grid: {out_width} x {out_height} px, "
          f"origin=({out_left:.1f}, {out_top:.1f}), res={res_x}m")

    profile = {
        "driver": "GTiff",
        "dtype": dtype,
        "count": 1,
        "width": out_width,
        "height": out_height,
        "crs": crs,
        "transform": out_transform,
        "nodata": nodata,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "BIGTIFF": "IF_SAFER",
    }

    with rasterio.open(output_path, "w", **profile) as dst:
        for i, meta in enumerate(metas):
            with rasterio.open(meta["path"]) as src:
                col_off = int(round((meta["bounds"].left - out_left) / res_x))
                row_off = int(round((out_top - meta["bounds"].top) / abs(res_y)))

                for row_start in range(0, src.height, BLOCK_ROWS):
                    row_count = min(BLOCK_ROWS, src.height - row_start)
                    src_window = Window(0, row_start, src.width, row_count)
                    data = src.read(1, window=src_window)

                    dst_window = Window(col_off, row_off + row_start, src.width, row_count)
                    dst.write(data, 1, window=dst_window)

            print(f"  [{i + 1}/{len(metas)}] wrote {os.path.basename(meta['path'])}")

    with rasterio.open(output_path) as check:
        print(f"  {label} mosaic complete: {check.width} x {check.height} px, "
              f"CRS={check.crs}, bounds={check.bounds}")
        data = check.read(1)
        valid = data != nodata
        if valid.sum() > 0 and dtype != "uint8":
            print(f"  value range (valid pixels): "
                  f"[{data[valid].min():.4f}, {data[valid].max():.4f}], mean={data[valid].mean():.4f}")


class_paths = sorted(
    p for p in glob.glob(os.path.join(PREDICTION_TILES_DIR, "*_class.tif"))
    if os.path.basename(p).replace("_class.tif", "") in deduped_tile_bases
)
print(f"\nUsing {len(class_paths)} class tiles matching the deduped tile set "
      f"(out of {len(glob.glob(os.path.join(PREDICTION_TILES_DIR, '*_class.tif')))} total).")

build_mosaic_geotiff(class_paths, os.path.join(FINAL_MAPS_DIR, "class_mosaic.tif"),
                      "class", "uint8", CLASS_NODATA)
build_mosaic_geotiff([p for p in erosion_index_paths if os.path.exists(p)],
                      os.path.join(FINAL_MAPS_DIR, "erosion_index_mosaic.tif"),
                      "erosion_index", "float32", FLOAT_NODATA)
build_mosaic_geotiff([p for p in entropy_paths if os.path.exists(p)],
                      os.path.join(FINAL_MAPS_DIR, "entropy_mosaic.tif"),
                      "entropy", "float32", FLOAT_NODATA)

# --------------------------------------------------
# ORD-VAR UNCERTAINTY MOSAICS (new) - no per-tile computation needed
# here, these were already produced per-pixel by
# run_rf6class_inference_per_tile.py; just filter to the deduped tile
# set (same set used for class/proba above, for consistency across all
# six outputs) and mosaic directly.
# --------------------------------------------------

if INCLUDE_ORDVAR_UNCERTAINTY_MAPS:
    ordvar_layers = [
        ("total_uncertainty_ordvar", "total_uncertainty_ordvar"),
        ("aleatoric_ordvar", "aleatoric_ordvar"),
        ("epistemic_ordvar", "epistemic_ordvar"),
    ]

    for suffix, label in ordvar_layers:
        all_layer_paths = glob.glob(os.path.join(PREDICTION_TILES_DIR, f"*_{suffix}.tif"))
        layer_paths = sorted(
            p for p in all_layer_paths
            if os.path.basename(p).replace(f"_{suffix}.tif", "") in deduped_tile_bases
        )
        print(f"\nUsing {len(layer_paths)} {label} tiles matching the deduped tile set "
              f"(out of {len(all_layer_paths)} total).")

        if len(layer_paths) == 0:
            print(f"  WARNING: no {suffix} tiles found in {PREDICTION_TILES_DIR}. "
                  f"Confirm run_rf6class_inference_per_tile.py was run with "
                  f"WRITE_UNCERTAINTY=True, or set INCLUDE_ORDVAR_UNCERTAINTY_MAPS=False "
                  f"to suppress this warning.")
            continue

        build_mosaic_geotiff(
            layer_paths,
            os.path.join(FINAL_MAPS_DIR, f"{label}_mosaic.tif"),
            label, "float32", UNCERTAINTY_NODATA
        )

print(f"\nDONE. Final maps in {FINAL_MAPS_DIR}:")
print("  class_mosaic.tif                     - predicted class (0-5, erosion severity)")
print("  erosion_index_mosaic.tif             - continuous 0-5 ordinal severity score")
print("  entropy_mosaic.tif                   - ordinal variance (class^2, unnormalized), "
      "single-pass statistic from the forest's averaged probabilities - "
      "feed into 1/variance for rINLA precision, or sqrt() for +/- N classes display")
if INCLUDE_ORDVAR_UNCERTAINTY_MAPS:
    print("  total_uncertainty_ordvar_mosaic.tif  - ord-var (Haas & Hullermeier 2026) total "
          f"uncertainty, ensemble-decomposed via streaming per-tree accumulation, "
          f"range [0, {MAX_ORDVAR_TOTAL_REFERENCE:.2f}]")
    print("  aleatoric_ordvar_mosaic.tif          - irreducible component: genuine, "
          "well-evidenced ordinal ambiguity")
    print("  epistemic_ordvar_mosaic.tif          - reducible component: uncertainty from "
          "tree-to-tree disagreement (e.g. sparse training coverage)")