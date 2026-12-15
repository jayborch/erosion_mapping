"""
07_build_training_table.py — collapse fused (n_bands, 5, 5) patches into one
tabular row per (point, year), ready for RF training.

Spatial collapse strategy differs by modality:
  - S2 bands: MEAN only. No std - patch-level spatial variability was
    judged too confounded by cloud-driven missingness patterns to trust
    (see prior discussion: the number of valid pixels per patch is
    correlated with local conditions, not just noise, so a std computed
    from a variable and cloud-dependent sample size isn't comparable
    across points).
  - S1 bands: MEAN and STD. SAR has no equivalent missingness-driven
    confound (no cloud masking, full patch always contributes), so
    within-patch backscatter variability is a cleaner signal here -
    plausible use: heterogeneous terrain roughness/moisture within a
    patch shows up as higher SAR backscatter std than a uniform surface.
  - DEM bands: MEAN only (not explicitly requested - this is an assumed
    default, consistent with dropping S2 spatial std; DEM patches are
    also small enough at 10m resolution that within-patch terrain std is
    unlikely to add much beyond what slope/curvature bands already
    capture directly). Flag if a different treatment is wanted.

No median collapse for any modality (not requested, and mean+std already
covers what's needed here).
"""

import os
import numpy as np
import pandas as pd
import geopandas as gpd
from tqdm import tqdm

import config  # all file paths live in pipeline/config.py

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

FUSED_DIR = config.FUSED_DIR
SHAPEFILE_PATH = config.POINTS_SHP
OUT_CSV = config.TRAINING_TABLE
OUT_DIR = os.path.dirname(OUT_CSV)

os.makedirs(OUT_DIR, exist_ok=True)

LABEL_FIELD = "rof_adal_s"   # erosion score, integer 0-5

# --------------------------------------------------
# LOAD LABELS + LAT/LON FROM SHAPEFILE
# --------------------------------------------------

gdf = gpd.read_file(SHAPEFILE_PATH)

if "globalid" not in gdf.columns:
    raise ValueError("Shapefile has no 'globalid' column - cannot join labels.")
if LABEL_FIELD not in gdf.columns:
    raise ValueError(f"Shapefile has no '{LABEL_FIELD}' column - check the field name.")

# --------------------------------------------------
# EXCLUSION FLAG FILTER
#
# GroLind_punktar.shp includes sites that should be excluded from
# analysis - excluded sites are coded with rof_adal_s = 0 rather than NA,
# meaning they would silently contaminate the "none" class if not
# filtered. This filter is ALSO now applied upstream, in the raw
# Sentinel-1/Sentinel-2 extraction scripts, so this is a defensive
# double-check (filtering an already-filtered set is a harmless no-op),
# not the sole gatekeeper it originally was before that upstream fix
# was made.
# --------------------------------------------------

EXCLUSION_FIELD = "reiturgerd"
VALID_PLOT_TYPE = "s21"

if EXCLUSION_FIELD not in gdf.columns:
    raise ValueError(f"Shapefile has no '{EXCLUSION_FIELD}' column - cannot "
                      f"apply the exclusion filter. Available columns: "
                      f"{list(gdf.columns)}")

n_before = len(gdf)
gdf = gdf[gdf[EXCLUSION_FIELD] == VALID_PLOT_TYPE].copy()
print(f"Shapefile rows after keeping only {EXCLUSION_FIELD} == "
      f"'{VALID_PLOT_TYPE}': {len(gdf)} (dropped {n_before - len(gdf)} "
      f"excluded/invalid sites)")

# Lat/lon needed in WGS84 (EPSG:4326) for spatial-block CV downstream.
if gdf.crs is None:
    print("WARNING: shapefile has no CRS defined. Assuming coordinates are "
          "already WGS84 (EPSG:4326) based on inspection, NOT reprojecting. "
          "If this assumption is wrong, lat/lon values below will be "
          "silently incorrect - verify against a known point if unsure.")
    gdf = gdf.set_crs("EPSG:4326")
    gdf_wgs84 = gdf
else:
    print(f"Shapefile CRS detected as: {gdf.crs} - reprojecting to EPSG:4326 for lat/lon.")
    gdf_wgs84 = gdf.to_crs("EPSG:4326")

label_lookup = {}
latlon_lookup = {}
skipped_null_geom = []

for i, row in gdf_wgs84.iterrows():
    gid = str(row["globalid"])
    label_lookup[gid] = row[LABEL_FIELD]

    if row.geometry is None or row.geometry.is_empty:
        skipped_null_geom.append(gid)
        continue

    latlon_lookup[gid] = (row.geometry.y, row.geometry.x)  # (lat, lon)

if skipped_null_geom:
    print(f"WARNING: {len(skipped_null_geom)} shapefile rows have null/empty "
          f"geometry - lat/lon will be NaN for these globalids: "
          f"{skipped_null_geom[:10]}{' ...' if len(skipped_null_geom) > 10 else ''}")

print(f"Loaded {len(label_lookup)} labels and {len(latlon_lookup)} coordinate "
      f"pairs from shapefile field '{LABEL_FIELD}'")

label_series = pd.Series(list(label_lookup.values()))
print("Label value counts in source shapefile (sanity check, includes any "
      "points that may not end up in the fused set):")
print(label_series.value_counts(dropna=False).sort_index())
print()


# --------------------------------------------------
# PER-BAND COLLAPSE STRATEGY
# --------------------------------------------------

def collapse_stats_for_band(band_name):
    """Returns the list of stats ('mean', 'std') to compute for this band,
    based on its modality prefix."""
    if band_name.startswith("S1_"):
        return ["mean", "std"]
    # S2_* and DEM bands (no prefix) both get mean-only
    return ["mean"]


STAT_FUNCS = {
    "mean": np.nanmean,
    "std": np.nanstd,
}


# --------------------------------------------------
# PROCESS ONE FUSED FILE
# --------------------------------------------------

def process_fused_file(path):

    data = np.load(path, allow_pickle=True)

    fused = data["fused"]                       # (n_bands, 5, 5)
    band_names = [str(b) for b in data["band_names"]]
    globalid = str(data["globalid"])
    year = str(data["year"])

    row = {"globalid": globalid, "year": year}

    lat, lon = latlon_lookup.get(globalid, (np.nan, np.nan))
    row["lat"] = lat
    row["lon"] = lon

    row["has_s2"] = bool(data["has_s2"])
    row["has_s1"] = bool(data["has_s1"])
    row["has_dem"] = bool(data["has_dem"])
    row["n_scenes_s2"] = float(data["n_scenes_s2"]) if data["n_scenes_s2"] is not None else np.nan
    row["n_scenes_s1"] = float(data["n_scenes_s1"]) if data["n_scenes_s1"] is not None else np.nan
    row["n_usable_scenes_s2"] = float(data["n_usable_scenes_s2"]) \
        if "n_usable_scenes_s2" in data and data["n_usable_scenes_s2"] is not None else np.nan
    row["n_valid_pixelobs_s2"] = float(data["n_valid_pixelobs_s2"]) \
        if "n_valid_pixelobs_s2" in data and data["n_valid_pixelobs_s2"] is not None else np.nan
    row["relative_orbit"] = float(data["relative_orbit"]) if data["relative_orbit"] is not None else np.nan
    row["orbit_state"] = str(data["orbit_state"]) if data["orbit_state"] is not None else None

    # spatial collapse - stats chosen per band per collapse_stats_for_band()
    for i, band in enumerate(band_names):
        band_patch = fused[i]
        for stat_name in collapse_stats_for_band(band):
            value = STAT_FUNCS[stat_name](band_patch)
            row[f"{band}_{stat_name}"] = float(value) if np.isfinite(value) else np.nan

    label = label_lookup.get(globalid, np.nan)
    row[LABEL_FIELD] = label
    row["has_label"] = globalid in label_lookup and not pd.isna(label)

    return row


# --------------------------------------------------
# RUN
# --------------------------------------------------

files = [f for f in os.listdir(FUSED_DIR) if f.endswith(".npz")]

records = []
for f in tqdm(files):
    try:
        records.append(process_fused_file(os.path.join(FUSED_DIR, f)))
    except Exception as e:
        print(f"Failed to process {f}: {e}")

df = pd.DataFrame(records)

# --------------------------------------------------
# REPORT + SAVE
# --------------------------------------------------

n_total = len(df)
n_labeled = df["has_label"].sum()
n_unlabeled = n_total - n_labeled

print(f"\nTotal training rows assembled: {n_total}")
print(f"Rows with a matched label:     {n_labeled} ({100*n_labeled/n_total:.1f}%)")
print(f"Rows WITHOUT a matched label:  {n_unlabeled} ({100*n_unlabeled/n_total:.1f}%)")

if n_unlabeled > 0:
    unlabeled_path = os.path.join(OUT_DIR, "_unlabeled_rows.csv")
    df.loc[~df["has_label"], ["globalid", "year"]].to_csv(unlabeled_path, index=False)
    print(f"Unlabeled rows logged to: {unlabeled_path}")

print(f"\n{LABEL_FIELD} distribution among LABELED rows in the final table:")
print(df.loc[df["has_label"], LABEL_FIELD].value_counts(dropna=False).sort_index())

# Sanity check: Iceland's bounding box is roughly lat 63-67, lon -25 to -13.
valid_latlon = df[["lat", "lon"]].dropna()
if len(valid_latlon) > 0:
    lat_min, lat_max = valid_latlon["lat"].min(), valid_latlon["lat"].max()
    lon_min, lon_max = valid_latlon["lon"].min(), valid_latlon["lon"].max()
    print(f"\nLat range: [{lat_min:.4f}, {lat_max:.4f}] (expect ~63 to 67)")
    print(f"Lon range: [{lon_min:.4f}, {lon_max:.4f}] (expect ~-25 to -13)")
    if not (60 <= lat_min <= 68 and 60 <= lat_max <= 68 and -28 <= lon_min <= -10 and -28 <= lon_max <= -10):
        print("WARNING: lat/lon values fall outside Iceland's expected "
              "bounding box - check the CRS handling above before trusting "
              "these coordinates for spatial CV.")
else:
    print("\nWARNING: no valid lat/lon values found in the final table.")

df.to_csv(OUT_CSV, index=False)

print(f"\nDONE - training table saved to: {OUT_CSV}")
print(f"Columns: {df.shape[1]}, Rows: {df.shape[0]}")