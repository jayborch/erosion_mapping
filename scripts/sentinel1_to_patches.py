"""
sentinel1_to_patches.py — Sentinel-1 raw cube -> per-point tabular feature row

No quality-weighting apparatus, unlike the Sentinel-2 script. SAR has no
cloud-contamination problem to solve for: RTC penetrates cloud cover, so
there's nothing per-pixel to mask, no SCL-equivalent categorical quality
layer, and viewing-geometry consistency is already guaranteed upstream by
the orbit-grouping step in Stac_request_sentinel1.py (every retained
scene shares the same relative orbit/incidence angle). The only thing
left to decide here is whether a point has ENOUGH scenes at all for a
median to be meaningful - the same n>=3 robustness argument used for the
optical script (n=1 is just that one observation; n=2 is mathematically
identical to a mean; only at n=3 does a median discard a potential
outlier rather than blend it in). No sample_weight is produced.
"""

import os
import csv
import numpy as np
from tqdm import tqdm

# --------------------------------------------------
# PATHS
# --------------------------------------------------

RAW_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\s1_cubes"
OUT_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\s1_features"
REJECTED_LOG = os.path.join(OUT_DIR, "_rejected_low_quality.csv")

os.makedirs(OUT_DIR, exist_ok=True)

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

MIN_SCENES = 3  # point-level gate: minimum scenes for a median to have any robustness

# --------------------------------------------------
# CONVERSION HELPERS
# --------------------------------------------------

def to_db(x):
    """Linear power -> dB. Non-positive values (nodata/noise-floor
    artifacts) are treated as missing, not silently floored, since
    log10 of a non-positive value is undefined."""
    x_safe = np.where(x > 0, x, np.nan)
    return 10.0 * np.log10(x_safe)


def compute_rvi(vv, vh):
    """Dual-pol Radar Vegetation Index (Sentinel-1 VV/VH formulation):
    RVI = 4 * VH / (VV + VH). Computed in LINEAR power, not dB - this is
    a physically-motivated ratio and must be computed before any log
    conversion."""
    denom = vv + vh
    with np.errstate(invalid="ignore", divide="ignore"):
        rvi = 4.0 * vh / denom
    rvi = np.where(denom > 0, rvi, np.nan)
    return rvi


def compute_ratio(vv, vh):
    """VV/VH ratio in linear power. Also computed pre-dB, for the same
    reason as RVI."""
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = vv / vh
    ratio = np.where(vh > 0, ratio, np.nan)
    return ratio


# --------------------------------------------------
# PROCESS CUBE
# --------------------------------------------------

def process_cube(npz_file):

    data = np.load(npz_file, allow_pickle=True)
    cube = data["cube"]
    globalid = str(data["globalid"]) if "globalid" in data else os.path.basename(npz_file)
    relative_orbit = data["relative_orbit"].item() if "relative_orbit" in data else None
    orbit_state = str(data["orbit_state"]) if "orbit_state" in data else None

    crs = str(data["crs"]) if "crs" in data else None
    transform = data["transform"] if "transform" in data else None
    bounds = data["bounds"] if "bounds" in data else None

    if cube.ndim != 4:
        return {"globalid": globalid, "n_scenes": 0,
                "relative_orbit": relative_orbit, "orbit_state": orbit_state,
                "reason": "malformed_cube_ndim"}

    n_time = cube.shape[0]

    if n_time < MIN_SCENES:
        return {"globalid": globalid, "n_scenes": n_time,
                "relative_orbit": relative_orbit, "orbit_state": orbit_state,
                "reason": f"below_min_scenes(<{MIN_SCENES})"}

    # cube: (time, 2, 5, 5) - linear power, VV then VH, NaN already
    # marking genuinely missing pixels (nodata / boundless edge reads)
    VV = cube[:, 0].astype(np.float32)
    VH = cube[:, 1].astype(np.float32)

    # treat non-positive backscatter as missing (noise-floor/nodata
    # artifacts), same convention as to_db()
    VV = np.where(VV > 0, VV, np.nan)
    VH = np.where(VH > 0, VH, np.nan)

    # --------------------------------------------------
    # DERIVED INDICES (linear power, per time step, THEN composited)
    # --------------------------------------------------

    ratio_raw = compute_ratio(VV, VH)   # VV/VH, linear
    rvi_raw = compute_rvi(VV, VH)       # 4*VH/(VV+VH), linear

    VV_db_raw = to_db(VV)
    VH_db_raw = to_db(VH)

    # --------------------------------------------------
    # TEMPORAL COMPOSITE - full nanmedian across ALL available scenes.
    # No masking beyond genuinely-missing (NaN) pixels - there's no
    # "bad" class to exclude, unlike SCL for optical.
    # --------------------------------------------------

    with np.errstate(invalid="ignore"):
        VV_db_med = np.nanmedian(VV_db_raw, axis=0)
        VH_db_med = np.nanmedian(VH_db_raw, axis=0)
        ratio_med = np.nanmedian(ratio_raw, axis=0)
        rvi_med = np.nanmedian(rvi_raw, axis=0)

    feature_order = ["VV_dB", "VH_dB", "VV_VH_ratio", "RVI"]
    features = np.stack(
        [VV_db_med, VH_db_med, ratio_med, rvi_med], axis=0
    ).astype(np.float32)

    # Pixels with zero valid observations across the whole series are
    # genuinely NaN after nanmedian - kept as NaN, not fabricated to 0.0,
    # with an explicit per-pixel validity mask alongside (same convention
    # as the optical script).
    pixel_valid = ~np.isnan(features[0])
    n_invalid_pixels = int((~pixel_valid).sum())

    # --------------------------------------------------
    # SAVE
    # --------------------------------------------------

    out_file = os.path.join(OUT_DIR, os.path.basename(npz_file))

    np.savez_compressed(
        out_file,
        features=features,                # (4, 5, 5): VV_dB, VH_dB, VV/VH, RVI - may contain NaN
        feature_order=np.array(feature_order),
        pixel_valid=pixel_valid,          # (5, 5) bool
        n_invalid_pixels=n_invalid_pixels,
        n_scenes=int(n_time),
        globalid=globalid,
        relative_orbit=relative_orbit,
        orbit_state=orbit_state,
        crs=crs,
        transform=transform,
        bounds=bounds,
    )

    return None

# --------------------------------------------------
# RUN
# --------------------------------------------------

files = [
    os.path.join(RAW_DIR, f)
    for f in os.listdir(RAW_DIR)
    if f.endswith(".npz")
]

rejected = []
n_accepted = 0

for f in tqdm(files):
    try:
        result = process_cube(f)
        if result is not None:
            rejected.append(result)
        else:
            n_accepted += 1
    except Exception as e:
        print("FAILED:", os.path.basename(f))
        print(e)
        rejected.append({"globalid": os.path.basename(f), "n_scenes": "",
                          "relative_orbit": "", "orbit_state": "",
                          "reason": f"exception: {e!r}"})

if rejected:
    with open(REJECTED_LOG, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["globalid", "n_scenes", "relative_orbit", "orbit_state", "reason"]
        )
        writer.writeheader()
        writer.writerows(rejected)

print(f"DONE. Accepted: {n_accepted}. Rejected: {len(rejected)} "
      f"(min_scenes={MIN_SCENES}) -> see {REJECTED_LOG}")