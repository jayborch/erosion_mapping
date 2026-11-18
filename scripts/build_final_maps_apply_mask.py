"""
apply_exclusion_mask.py — apply exclusion_mask.tif to all final
prediction maps (class, erosion_index, entropy, and the three ord-var
aleatoric/epistemic/total uncertainty layers).

Writes masked COPIES (e.g. class_mosaic_masked.tif), not overwrites -
keeps the unmasked originals around for reference/debugging. Row-chunked
processing for memory safety, consistent with the rest of this pipeline.

Grid alignment (CRS, transform, width, height) between the mask and each
map is explicitly checked before touching any data - the mask was built
against class_mosaic.tif's exact grid, so this should always pass, but a
silent mismatch here would misalign the mask against the data with no
other warning sign.

The three ord-var uncertainty layers (total/aleatoric/epistemic) get the
SAME masking treatment as erosion_index and the existing entropy layer -
the underlying RF model was never trained to predict over water/cities/
roads/glaciers, so its uncertainty estimates in those regions are as
out-of-distribution and untrustworthy as its class predictions are, and
should be excluded from any spatial-structure analysis (e.g. Moran's I,
training-density correlation) run downstream of this script.
"""

import os
import numpy as np
import rasterio
from rasterio.windows import Window

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

FINAL_MAPS_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\predictions\final_maps_rf6class"

MASK_PATH = os.path.join(FINAL_MAPS_DIR, "exclusion_mask.tif")

MAPS = [
    # (input filename, output filename, nodata value, dtype)
    ("class_mosaic.tif", "class_mosaic_masked.tif", 255, "uint8"),
    ("erosion_index_mosaic.tif", "erosion_index_mosaic_masked.tif", -9999.0, "float32"),
    ("entropy_mosaic.tif", "entropy_mosaic_masked.tif", -9999.0, "float32"),
    # ord-var (Haas & Hullermeier 2026) ensemble-decomposed uncertainty,
    # from run_rf6class_inference_per_tile.py + build_final_maps.py -
    # same masking treatment as the other continuous layers, since
    # out-of-distribution habitat classes (water/cities/roads/glaciers)
    # should be excluded here too, not just from class/erosion_index.
    ("total_uncertainty_ordvar_mosaic.tif", "total_uncertainty_ordvar_mosaic_masked.tif", -9999.0, "float32"),
    ("aleatoric_ordvar_mosaic.tif", "aleatoric_ordvar_mosaic_masked.tif", -9999.0, "float32"),
    ("epistemic_ordvar_mosaic.tif", "epistemic_ordvar_mosaic_masked.tif", -9999.0, "float32"),
]

BLOCK_ROWS = 512

# --------------------------------------------------
# APPLY MASK TO ONE MAP
# --------------------------------------------------

def apply_mask_to_map(mask_path, in_path, out_path, nodata_value, dtype):
    print(f"\n{os.path.basename(in_path)} -> {os.path.basename(out_path)}")

    with rasterio.open(mask_path) as mask_src, rasterio.open(in_path) as data_src:
        # Grid alignment check - must match exactly before touching data.
        if (mask_src.crs != data_src.crs
                or mask_src.transform != data_src.transform
                or mask_src.width != data_src.width
                or mask_src.height != data_src.height):
            raise ValueError(
                f"Grid mismatch between {mask_path} and {in_path} - "
                f"mask: {mask_src.width}x{mask_src.height}, CRS={mask_src.crs}, "
                f"transform={mask_src.transform}; "
                f"data: {data_src.width}x{data_src.height}, CRS={data_src.crs}, "
                f"transform={data_src.transform}. Not safe to proceed - "
                f"rebuild the mask against this map's exact grid first."
            )

        profile = data_src.profile.copy()
        profile.update(dtype=dtype, nodata=nodata_value, compress="lzw")

        n_masked = 0
        n_total = 0

        with rasterio.open(out_path, "w", **profile) as dst:
            for row_start in range(0, data_src.height, BLOCK_ROWS):
                row_count = min(BLOCK_ROWS, data_src.height - row_start)
                window = Window(0, row_start, data_src.width, row_count)

                mask_block = mask_src.read(1, window=window)
                data_block = data_src.read(1, window=window)

                exclude = mask_block == 1
                out_block = np.where(exclude, nodata_value, data_block).astype(dtype)

                dst.write(out_block, 1, window=window)

                n_masked += exclude.sum()
                n_total += exclude.size

        print(f"  Masked (set to nodata): {n_masked:,} / {n_total:,} pixels "
              f"({100*n_masked/n_total:.1f}%)")


# --------------------------------------------------
# RUN
# --------------------------------------------------

if not os.path.exists(MASK_PATH):
    raise FileNotFoundError(
        f"Exclusion mask not found at {MASK_PATH} - run build_exclusion_mask.py first."
    )

for in_name, out_name, nodata_value, dtype in MAPS:
    in_path = os.path.join(FINAL_MAPS_DIR, in_name)
    out_path = os.path.join(FINAL_MAPS_DIR, out_name)

    if not os.path.exists(in_path):
        print(f"\nSKIPPING {in_name} - not found at {in_path}")
        continue

    apply_mask_to_map(MASK_PATH, in_path, out_path, nodata_value, dtype)

print(f"\nDONE. Masked maps written to {FINAL_MAPS_DIR}:")
for _, out_name, _, _ in MAPS:
    print(f"  {out_name}")