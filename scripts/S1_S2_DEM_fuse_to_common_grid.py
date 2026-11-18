"""
fuse_patches.py — combine S2 + S1 + DEM patches into one per-(point,year)
tabular feature stack, reprojected onto a common ISN93 grid.

Band lists (S2_BAND_NAMES, S1_BAND_NAMES) are read DYNAMICALLY from the
feature_order saved in the actual npz files, not hardcoded - a hardcoded
list silently drifts out of sync whenever the upstream extraction script's
band composition changes (this happened twice already: S2 grew from 6
bands including a quality band to 14 continuous+index bands with no
quality band; S1 dropped its quality band from 5 to 4). A per-file
validation check below catches any remaining inconsistency (e.g. an old
npz file left over from a previous pipeline version) rather than silently
misaligning bands across points with different band counts.

quality_mean (S1 and S2) no longer exists upstream - replaced by
n_usable_scenes (S2 only; S1 carries no quality/weight field, per the
"SAR doesn't need a coverage-based quality metric" design decision).
"""

import os
import csv
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin, array_bounds
from rasterio.crs import CRS
from tqdm import tqdm

# --------------------------------------------------
# PATHS
# --------------------------------------------------

DATA_PATH = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\data\GroLind_punktar.shp"
S2_FEATURES_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\cubes_features"
S1_FEATURES_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\s1_features"
DEM_PATCH_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\dem_patches"

OUT_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\fused"
FUSION_LOG = os.path.join(OUT_DIR, "_fusion_log.csv")

os.makedirs(OUT_DIR, exist_ok=True)

# --------------------------------------------------
# TARGET GRID
# National CRS (ISN93) rather than a UTM zone, since Iceland spans
# multiple UTM zones (26N/27N/28N) - a single UTM zone would distort
# areas near its edges. Also matches the DEM's and shapefile's native CRS.
# --------------------------------------------------

TARGET_CRS = CRS.from_epsg(3057)
WIN_SIZE = 5
R = WIN_SIZE // 2
PIXEL_SIZE = 10.0

# DEM_to_patches.py saves `patch` in this fixed order, plus
# aspect_sin/aspect_cos as separate arrays (these two aren't part of
# `band_names` in that script's output, so listed explicitly here)
DEM_CORE_BAND_NAMES = ["elevation", "slope", "aspect", "plan_curv",
                        "prof_curv", "flowacc", "twi"]
DEM_BAND_NAMES = DEM_CORE_BAND_NAMES + ["aspect_sin", "aspect_cos"]

# --------------------------------------------------
# LOAD POINT COORDINATES IN TARGET CRS
# --------------------------------------------------

gdf = gpd.read_file(DATA_PATH)
if gdf.crs is None:
    gdf = gdf.set_crs("EPSG:3057")
gdf_target = gdf.to_crs(TARGET_CRS)

coords_by_id = {}
skipped_null_geom = []

for i, row in gdf_target.iterrows():
    gid = str(gdf.loc[i, "globalid"]) if "globalid" in gdf.columns else str(i)

    if row.geometry is None or row.geometry.is_empty:
        skipped_null_geom.append(gid)
        continue

    coords_by_id[gid] = (row.geometry.x, row.geometry.y)

if skipped_null_geom:
    print(f"WARNING: {len(skipped_null_geom)} shapefile rows have null/empty "
          f"geometry and were skipped: {skipped_null_geom[:10]}"
          f"{' ...' if len(skipped_null_geom) > 10 else ''}")

# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def build_target_transform(x, y):
    """Fixed north-up WIN_SIZE x WIN_SIZE window at PIXEL_SIZE resolution,
    centered on (x, y), already expressed in TARGET_CRS."""
    left = x - R * PIXEL_SIZE
    top = y + R * PIXEL_SIZE
    return from_origin(left, top, PIXEL_SIZE, PIXEL_SIZE)


def reproject_band(src_array, src_crs_wkt, src_transform_6, dst_transform,
                    resampling=Resampling.bilinear):
    """Reproject a single 2D band array from its saved source grid onto
    the point's target grid."""
    src_crs = CRS.from_wkt(src_crs_wkt)
    src_transform = rasterio.Affine(*src_transform_6)

    dst = np.full((WIN_SIZE, WIN_SIZE), np.nan, dtype=np.float32)

    reproject(
        source=src_array.astype(np.float32),
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=TARGET_CRS,
        resampling=resampling,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    return dst


def parse_globalid_year(filename):
    """Filenames are '{globalid}_{year}.npz'. globalid itself may contain
    hyphens/braces but not underscores, so split on the LAST underscore."""
    stem = filename[:-4]  # strip .npz
    globalid, _, year = stem.rpartition("_")
    return globalid, year


# --------------------------------------------------
# DISCOVER AVAILABLE (globalid, year) COMBINATIONS
# --------------------------------------------------

s2_files = {f for f in os.listdir(S2_FEATURES_DIR) if f.endswith(".npz")}
s1_files = {f for f in os.listdir(S1_FEATURES_DIR) if f.endswith(".npz")}

s2_keys = {parse_globalid_year(f): f for f in s2_files}
s1_keys = {parse_globalid_year(f): f for f in s1_files}

all_keys = set(s2_keys.keys()) | set(s1_keys.keys())

print(f"S2 point/years: {len(s2_keys)}, S1 point/years: {len(s1_keys)}, "
      f"union: {len(all_keys)}")

# --------------------------------------------------
# DETERMINE BAND NAMES FROM ACTUAL FILES (not hardcoded - see module
# docstring). Reference taken from the first file of each modality;
# every subsequent file is checked against it.
# --------------------------------------------------

def get_reference_band_order(files_by_key, features_dir, prefix):
    if not files_by_key:
        return []
    first_file = next(iter(files_by_key.values()))
    d = np.load(os.path.join(features_dir, first_file), allow_pickle=True)
    if "feature_order" not in d:
        raise KeyError(
            f"{first_file} has no 'feature_order' key - was it produced by "
            f"an old version of the extraction script? Re-run extraction first."
        )
    order = [str(b) for b in d["feature_order"]]
    return [f"{prefix}_{b}" for b in order], order


S2_BAND_NAMES, S2_RAW_ORDER = get_reference_band_order(s2_keys, S2_FEATURES_DIR, "S2") \
    if s2_keys else ([], [])
S1_BAND_NAMES, S1_RAW_ORDER = get_reference_band_order(s1_keys, S1_FEATURES_DIR, "S1") \
    if s1_keys else ([], [])

print(f"S2 band order ({len(S2_RAW_ORDER)}): {S2_RAW_ORDER}")
print(f"S1 band order ({len(S1_RAW_ORDER)}): {S1_RAW_ORDER}")

ALL_BAND_NAMES = S2_BAND_NAMES + S1_BAND_NAMES + DEM_BAND_NAMES


def validate_band_order(data, expected_order, label, globalid, year):
    if "feature_order" not in data:
        return False  # old-format file, treat as unusable rather than guessing
    actual = [str(b) for b in data["feature_order"]]
    if actual != expected_order:
        print(f"WARNING: {label} band order mismatch for {globalid}, {year} - "
              f"expected {expected_order}, got {actual}. Skipping this modality "
              f"for this point rather than risk band misalignment.")
        return False
    return True


# --------------------------------------------------
# PROCESS ONE (globalid, year)
# --------------------------------------------------

def process_key(globalid, year):

    if globalid not in coords_by_id:
        return None, {"globalid": globalid, "year": year,
                       "reason": "globalid_not_in_shapefile"}

    x, y = coords_by_id[globalid]
    target_transform = build_target_transform(x, y)

    band_arrays = []
    meta = {"globalid": globalid, "year": year,
            "has_s2": False, "has_s1": False, "has_dem": False,
            "n_usable_scenes_s2": np.nan, "n_valid_pixelobs_s2": np.nan, "n_scenes_s2": np.nan,
            "n_scenes_s1": np.nan,
            "relative_orbit": np.nan, "orbit_state": None}

    # --- Sentinel-2 ---
    s2_key = (globalid, year)
    s2_ok = False
    if s2_key in s2_keys:
        s2_data = np.load(os.path.join(S2_FEATURES_DIR, s2_keys[s2_key]), allow_pickle=True)
        has_crs = "crs" in s2_data and s2_data["crs"] is not None and str(s2_data["crs"]) != "None"
        if has_crs and validate_band_order(s2_data, S2_RAW_ORDER, "S2", globalid, year):
            s2_features = s2_data["features"]
            for b in range(s2_features.shape[0]):
                band_arrays.append(reproject_band(
                    s2_features[b], str(s2_data["crs"]), s2_data["transform"],
                    target_transform
                ))
            meta["has_s2"] = True
            meta["n_usable_scenes_s2"] = int(s2_data["n_usable_scenes"]) \
                if "n_usable_scenes" in s2_data else np.nan
            meta["n_valid_pixelobs_s2"] = int(s2_data["n_valid_pixelobs"]) \
                if "n_valid_pixelobs" in s2_data else np.nan
            meta["n_scenes_s2"] = int(s2_data["n_scenes"])
            s2_ok = True
    if not s2_ok:
        band_arrays.extend([np.full((WIN_SIZE, WIN_SIZE), np.nan, dtype=np.float32)
                             for _ in S2_BAND_NAMES])

    # --- Sentinel-1 ---
    s1_key = (globalid, year)
    s1_ok = False
    if s1_key in s1_keys:
        s1_data = np.load(os.path.join(S1_FEATURES_DIR, s1_keys[s1_key]), allow_pickle=True)
        has_crs = "crs" in s1_data and s1_data["crs"] is not None and str(s1_data["crs"]) != "None"
        if has_crs and validate_band_order(s1_data, S1_RAW_ORDER, "S1", globalid, year):
            s1_features = s1_data["features"]
            for b in range(s1_features.shape[0]):
                band_arrays.append(reproject_band(
                    s1_features[b], str(s1_data["crs"]), s1_data["transform"],
                    target_transform
                ))
            meta["has_s1"] = True
            meta["n_scenes_s1"] = int(s1_data["n_scenes"])
            meta["relative_orbit"] = int(s1_data["relative_orbit"]) \
                if s1_data["relative_orbit"] is not None else np.nan
            meta["orbit_state"] = str(s1_data["orbit_state"]) \
                if s1_data["orbit_state"] is not None else None
            s1_ok = True
    if not s1_ok:
        band_arrays.extend([np.full((WIN_SIZE, WIN_SIZE), np.nan, dtype=np.float32)
                             for _ in S1_BAND_NAMES])

    # --- Terrain (keyed by globalid only, reused across years) ---
    dem_path = os.path.join(DEM_PATCH_DIR, f"{globalid}.npz")
    if os.path.exists(dem_path):
        dem_data = np.load(dem_path, allow_pickle=True)
        dem_patch = dem_data["patch"]  # (7, 5, 5)
        for b in range(dem_patch.shape[0]):
            band_arrays.append(reproject_band(
                dem_patch[b], str(dem_data["crs"]), dem_data["transform"],
                target_transform
            ))
        # aspect_sin/aspect_cos already derived, resample as continuous bands
        band_arrays.append(reproject_band(
            dem_data["aspect_sin"], str(dem_data["crs"]), dem_data["transform"],
            target_transform
        ))
        band_arrays.append(reproject_band(
            dem_data["aspect_cos"], str(dem_data["crs"]), dem_data["transform"],
            target_transform
        ))
        meta["has_dem"] = True
    else:
        band_arrays.extend([np.full((WIN_SIZE, WIN_SIZE), np.nan, dtype=np.float32)
                             for _ in DEM_BAND_NAMES])

    if not (meta["has_s2"] or meta["has_s1"] or meta["has_dem"]):
        return None, {"globalid": globalid, "year": year,
                       "reason": "no_modality_available"}

    fused = np.stack(band_arrays, axis=0).astype(np.float32)  # (n_bands, 5, 5)

    bounds = array_bounds(WIN_SIZE, WIN_SIZE, target_transform)

    return {
        "fused": fused,
        "band_names": ALL_BAND_NAMES,
        "crs": TARGET_CRS.to_wkt(),
        "transform": np.array(target_transform)[:6],
        "bounds": np.array(bounds),
        **meta
    }, None


# --------------------------------------------------
# RUN
# --------------------------------------------------

log_rows = []
n_ok = 0

for globalid, year in tqdm(sorted(all_keys)):

    try:
        result, rejection = process_key(globalid, year)
    except Exception as e:
        print(f"Fusion failed: {globalid}, {year}, error: {e}")
        log_rows.append({"globalid": globalid, "year": year,
                          "reason": f"exception: {e}",
                          "has_s2": None, "has_s1": None, "has_dem": None})
        continue

    if rejection is not None:
        log_rows.append({**rejection, "has_s2": None, "has_s1": None, "has_dem": None})
        continue

    out_path = os.path.join(OUT_DIR, f"{globalid}_{year}.npz")
    np.savez_compressed(
        out_path,
        fused=result["fused"],
        band_names=result["band_names"],
        globalid=result["globalid"],
        year=result["year"],
        crs=result["crs"],
        transform=result["transform"],
        bounds=result["bounds"],
        has_s2=result["has_s2"],
        has_s1=result["has_s1"],
        has_dem=result["has_dem"],
        n_usable_scenes_s2=result["n_usable_scenes_s2"],
        n_valid_pixelobs_s2=result["n_valid_pixelobs_s2"],
        n_scenes_s2=result["n_scenes_s2"],
        n_scenes_s1=result["n_scenes_s1"],
        relative_orbit=result["relative_orbit"],
        orbit_state=result["orbit_state"],
    )
    n_ok += 1

    log_rows.append({"globalid": globalid, "year": year, "reason": "ok",
                      "has_s2": result["has_s2"], "has_s1": result["has_s1"],
                      "has_dem": result["has_dem"]})

with open(FUSION_LOG, "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=["globalid", "year", "reason",
                                             "has_s2", "has_s1", "has_dem"])
    writer.writeheader()
    writer.writerows(log_rows)

print(f"DONE - {n_ok} fused patches written to {OUT_DIR}")
print(f"Full log (including missing-modality flags): {FUSION_LOG}")