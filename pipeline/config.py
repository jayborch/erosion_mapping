"""
config.py — single source of truth for every file path in the pipeline.

All paths are built from PROJECT_ROOT. Set it once per machine with the
EROSION_PROJECT_ROOT environment variable, e.g. (Windows PowerShell):

    setx EROSION_PROJECT_ROOT "C:\\Users\\<you>\\Desktop\\erosion mapping2"

If the variable isn't set, PROJECT_ROOT falls back to the repo root itself
(the folder above pipeline/), so a checkout with data/ and outputs/ inside
it works with no setup - both folders are git-ignored.

Every pipeline script does `import config` - this works because Python
puts the running script's own folder (pipeline/) on sys.path.
"""

import os

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.environ.get("EROSION_PROJECT_ROOT", _REPO_ROOT)

# --------------------------------------------------
# MAP YEAR - which summer to build the country-wide map for (stages 09-13).
# Change it here, or override for one run without editing this file:
#     PowerShell:  $env:EROSION_YEAR = "2023"; python pipeline\09_build_inference_tiles_pc.py
# Training (stages 01-08) is NOT affected: each field point is extracted
# for its own survey year, taken from the shapefile.
# --------------------------------------------------
YEAR = int(os.environ.get("EROSION_YEAR", 2025))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")

# --------------------------------------------------
# Inputs (not produced by this pipeline)
# --------------------------------------------------
POINTS_SHP = os.path.join(DATA_DIR, "GroLind_punktar.shp")
ICELAND_BOUNDARY = os.path.join(DATA_DIR, "iceland_boundary.geojson")
HABITAT_RASTER = os.path.join(DATA_DIR, "NI_VG25r_3.utg", "ni_vg25r_3utg.tif")
HABITAT_DBF = os.path.join(DATA_DIR, "NI_VG25r_3.utg", "ni_vg25r_3utg.tif.vat.dbf")
DEM_5M = os.path.join(DATA_DIR, "projected_DEM.tif")          # used by 00b_dem_derivatives.R

# --------------------------------------------------
# Stage 00 - DEM derivatives (R/SAGA)
# --------------------------------------------------
DEM_DERIV_DIR = os.path.join(PROJECT_ROOT, "outputs_dem_10m")
DEM_ELEVATION = os.path.join(DEM_DERIV_DIR, "dem_10m.tif")
DEM_SLOPE = os.path.join(DEM_DERIV_DIR, "slope.tif")

# --------------------------------------------------
# Stages 01-06 - point-level training features
# --------------------------------------------------
S2_CUBES_DIR = os.path.join(OUTPUTS_DIR, "cubes_raw")
S1_CUBES_DIR = os.path.join(OUTPUTS_DIR, "s1_cubes")
S2_FEATURES_DIR = os.path.join(OUTPUTS_DIR, "cubes_features")
S1_FEATURES_DIR = os.path.join(OUTPUTS_DIR, "s1_features")
DEM_PATCH_DIR = os.path.join(OUTPUTS_DIR, "dem_patches")
FUSED_DIR = os.path.join(OUTPUTS_DIR, "fused")

# --------------------------------------------------
# Stage 07/08 - training table + newly trained model
# --------------------------------------------------
TRAINING_TABLE = os.path.join(OUTPUTS_DIR, "training_tables", "training_table.csv")
MODEL_DIR = os.path.join(OUTPUTS_DIR, "model")   # where stage 08 WRITES a freshly trained model

# --------------------------------------------------
# Frozen deployment model - the one stage 10 USES for every annual map.
# It lives inside the repo (models/<MODEL_VERSION>/), not under
# PROJECT_ROOT, so it travels with the code and is pinned by the git tag.
# A retrain never overwrites it: promote a new model to a new folder
# (e.g. models/M1-v2.0/) and change MODEL_VERSION here.
# --------------------------------------------------
MODEL_VERSION = "M1-v1.0"
FROZEN_MODEL_DIR = os.path.join(_REPO_ROOT, "models", MODEL_VERSION)
MODEL_MANIFEST = os.path.join(FROZEN_MODEL_DIR, "manifest.json")
DEPLOYMENT_MODEL = os.path.join(
    FROZEN_MODEL_DIR, "rf_model_6class_fernandez8feat_DEPLOYMENT_ALLDATA_wnone.joblib"
)

# --------------------------------------------------
# Stages 09-13 - wall-to-wall inference + final maps
# --------------------------------------------------
# Each year gets its own folders, so maps for different years never
# overwrite each other, and each year has its own resume log in stage 09.
INFERENCE_TILES_DIR = os.path.join(OUTPUTS_DIR, "pc_inference_tiles", str(YEAR))
PREDICTIONS_DIR = os.path.join(OUTPUTS_DIR, "predictions", str(YEAR))
PREDICTION_TILES_DIR = os.path.join(PREDICTIONS_DIR, "prediction_tiles_rf6class")
FINAL_TILES_DIR = os.path.join(PREDICTIONS_DIR, "final_tiles_rf6class")
FINAL_MAPS_DIR = os.path.join(PREDICTIONS_DIR, "final_maps_rf6class")
CLASS_MOSAIC = os.path.join(FINAL_MAPS_DIR, "class_mosaic.tif")


if __name__ == "__main__":
    # `python pipeline/config.py` - print resolved paths and flag missing inputs
    print(f"PROJECT_ROOT = {PROJECT_ROOT}")
    print(f"YEAR         = {YEAR}")
    print(f"MODEL        = {MODEL_VERSION}\n")
    for name, value in sorted(globals().items()):
        if name.isupper() and isinstance(value, str) and os.sep in value and name != "PROJECT_ROOT":
            flag = "" if os.path.exists(value) else "   (missing)"
            print(f"{name:<22} {value}{flag}")
