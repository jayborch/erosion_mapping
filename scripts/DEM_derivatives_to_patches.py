"""
dem_to_patches.py — DEM-derived terrain patch extraction (5x5, matching
the S1/S2 patch footprint)

No quality gate. Unlike the temporal composites (S1/S2), there's no
statistical argument for a minimum-observation floor here - this is a
single static raster read per point, not a median over independent looks,
so there's no principled threshold to defend (a "valid fraction >= 0.5"
cutoff would just be an arbitrary line, not a robustness requirement).
valid_fraction and per-band NaN fractions are still computed and saved
as diagnostics, so any downstream step can inspect or filter on them
directly - but no point is excluded here.
"""

import os
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from pyproj import Transformer
from tqdm import tqdm

# --------------------------------------------------
# PATHS
# --------------------------------------------------

DATA_PATH = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\data\GroLind_punktar.shp"
DEM_DERIV_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs_dem_10m"
OUT_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\dem_patches"

os.makedirs(OUT_DIR, exist_ok=True)

# --------------------------------------------------
# DERIVATIVE RASTERS TO EXTRACT
# band name -> filename (must exist in DEM_DERIV_DIR)
# --------------------------------------------------

DERIVATIVES = {
    "elevation": "dem_10m.tif",
    "slope": "slope.tif",
    "aspect": "aspect.tif",
    "plan_curv": "plan_curv.tif",
    "prof_curv": "prof_curv.tif",
    "flowacc": "flowacc.tif",
    "twi": "twi.tif",
}

WIN_SIZE = 5
R = WIN_SIZE // 2

# --------------------------------------------------
# LOAD POINTS
# --------------------------------------------------

gdf = gpd.read_file(DATA_PATH)

if gdf.crs is None:
    gdf = gdf.set_crs("EPSG:3057")

# --------------------------------------------------
# OPEN ALL DERIVATIVE RASTERS ONCE
# --------------------------------------------------

band_names = list(DERIVATIVES.keys())
srcs = {}

for name, fname in DERIVATIVES.items():
    path = os.path.join(DEM_DERIV_DIR, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing derivative raster: {path}")
    srcs[name] = rasterio.open(path)

# sanity check: all derivatives should share the same grid (same source
# DEM, same SAGA export). If they don't, downstream stacking is invalid.
ref_name = band_names[0]
ref_crs = srcs[ref_name].crs
ref_transform = srcs[ref_name].transform
ref_shape = (srcs[ref_name].height, srcs[ref_name].width)

for name in band_names[1:]:
    if srcs[name].crs != ref_crs:
        print(f"WARNING: {name} CRS differs from {ref_name} - "
              f"{srcs[name].crs} vs {ref_crs}")
    if srcs[name].transform != ref_transform:
        print(f"WARNING: {name} transform differs from {ref_name} - "
              "derivatives may not be pixel-aligned with each other.")
    if (srcs[name].height, srcs[name].width) != ref_shape:
        print(f"WARNING: {name} shape differs from {ref_name} - "
              f"{(srcs[name].height, srcs[name].width)} vs {ref_shape}")

print(f"Reference CRS: {ref_crs}")
print(f"Reference transform: {ref_transform}")

# --------------------------------------------------
# UNIT CHECK - slope/aspect radians vs degrees. This now actually DRIVES
# the aspect sin/cos conversion below, instead of being a printed guess
# left for manual follow-up.
# --------------------------------------------------

def quick_range_check(name, src, sample_size=500):
    cx, cy = src.width // 2, src.height // 2
    half = sample_size // 2
    window = Window(
        max(cx - half, 0), max(cy - half, 0),
        min(sample_size, src.width), min(sample_size, src.height)
    )
    sample = src.read(1, window=window)
    valid = sample[np.isfinite(sample)]
    if valid.size == 0:
        return None
    return float(np.nanmin(valid)), float(np.nanmax(valid))


ASPECT_IS_DEGREES = None  # resolved below, used later to convert before sin/cos

for name in ["slope", "aspect"]:
    rng = quick_range_check(name, srcs[name])
    if rng is None:
        continue
    lo, hi = rng
    if name == "slope":
        unit_guess = "radians (0 - ~1.57)" if hi <= 2 * np.pi else "degrees (0 - 90)"
    else:
        is_degrees = hi > (2 * np.pi + 0.1)
        ASPECT_IS_DEGREES = is_degrees
        unit_guess = "degrees (0 - 360)" if is_degrees else "radians (0 - ~6.28)"
    print(f"{name}: observed range [{lo:.3f}, {hi:.3f}] -> detected as {unit_guess}")

if ASPECT_IS_DEGREES is None:
    print("WARNING: could not determine aspect units from center sample "
          "(no valid data there) - defaulting to assuming degrees. Verify manually.")
    ASPECT_IS_DEGREES = True

print(f"NOTE: aspect will be {'converted from degrees to radians' if ASPECT_IS_DEGREES else 'used as-is (already radians)'} "
      f"before computing aspect_sin/aspect_cos.\n")

# --------------------------------------------------
# TRANSFORMER (points are likely already in the DEM's CRS if both
# came from the same ISN93 workflow, but transform explicitly rather
# than assume)
# --------------------------------------------------

transformer = None
if gdf.crs.to_string() != ref_crs.to_string():
    transformer = Transformer.from_crs(gdf.crs, ref_crs, always_xy=True)

# --------------------------------------------------
# PROCESS POINT
# --------------------------------------------------

def process_point(globalid, geom_x, geom_y):

    if transformer is not None:
        x, y = transformer.transform(geom_x, geom_y)
    else:
        x, y = geom_x, geom_y

    row, col = srcs[ref_name].index(x, y)
    window = Window(col - R, row - R, WIN_SIZE, WIN_SIZE)

    bands = []
    for name in band_names:
        arr = srcs[name].read(
            1, window=window, boundless=True,
            fill_value=np.nan, out_dtype="float32"
        )
        bands.append(arr)

    patch = np.stack(bands, axis=0).astype(np.float32)  # (n_bands, 5, 5)

    valid_fraction = float(np.mean(np.isfinite(patch)))
    per_band_nan_frac = {
        name: float(np.isnan(patch[i]).mean()) for i, name in enumerate(band_names)
    }

    # geo metadata for this specific window - needed by the later
    # common-grid/fusion step, since S1/S2 patches don't carry this yet
    # and reconciling everything onto one grid requires knowing exactly
    # where each patch sits.
    window_transform = rasterio.windows.transform(window, ref_transform)
    bounds = rasterio.windows.bounds(window, ref_transform)

    # aspect is circular (0 deg == 360 deg) - a raw value misleads a
    # model treating numeric closeness as directional similarity, so
    # add sin/cos components alongside the raw band. Conversion to
    # radians (if needed) is now applied based on the unit check above,
    # not left as a manual TODO.
    aspect_idx = band_names.index("aspect")
    aspect_raw = patch[aspect_idx]
    aspect_for_trig = np.deg2rad(aspect_raw) if ASPECT_IS_DEGREES else aspect_raw
    aspect_sin = np.sin(aspect_for_trig).astype(np.float32)
    aspect_cos = np.cos(aspect_for_trig).astype(np.float32)

    return {
        "patch": patch,
        "band_names": band_names,
        "globalid": globalid,
        "crs": ref_crs.to_wkt(),
        "transform": np.array(window_transform)[:6],
        "bounds": np.array(bounds),
        "valid_fraction": valid_fraction,
        "per_band_nan_frac": per_band_nan_frac,
        "aspect_sin": aspect_sin,
        "aspect_cos": aspect_cos,
    }


# --------------------------------------------------
# RUN
# --------------------------------------------------

n_ok = 0
n_failed = 0

for i, row in tqdm(gdf.iterrows(), total=len(gdf)):

    globalid = gdf.loc[i, "globalid"] if "globalid" in gdf.columns else str(i)

    try:
        result = process_point(globalid, row.geometry.x, row.geometry.y)
    except Exception as e:
        print(f"Terrain patch failed: {globalid}, error: {e}")
        n_failed += 1
        continue

    out_path = os.path.join(OUT_DIR, f"{globalid}.npz")
    np.savez_compressed(
        out_path,
        patch=result["patch"],
        band_names=result["band_names"],
        globalid=result["globalid"],
        crs=result["crs"],
        transform=result["transform"],
        bounds=result["bounds"],
        valid_fraction=result["valid_fraction"],
        aspect_sin=result["aspect_sin"],
        aspect_cos=result["aspect_cos"],
    )
    n_ok += 1

for src in srcs.values():
    src.close()

print(f"DONE - {n_ok} terrain patches extracted, {n_failed} failed outright (exceptions, not quality-gated)")