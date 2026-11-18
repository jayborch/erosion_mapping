"""
sentinel2_to_patches.py — Sentinel-2 raw cube -> per-point tabular feature row

Design:

  1. PIXEL-LEVEL MASKING. Only SCL classes 2, 4, 5, 7 (dark area pixels,
     vegetation, not-vegetated/bare soil, unclassified) are treated as
     valid ground reflectance - matching the exclusion set of Fernandez
     et al. (2023, Remote Sens. 15(2):482, the directly-comparable
     Icelandic soil erosion study): cloud, cloud shadow, cirrus, snow,
     water, and no-data are excluded. Masking happens at the individual
     pixel-observation level, not by discarding whole scenes - a scene
     that's 40% cloudy still contributes its clean 60% to the composite.
     Underlying SCL product: Main-Knorn et al. (2017).

  2. COMPOSITING. Masked pixel-observations (NaN) are excluded from a
     per-band nanmedian across the time axis.

  3. USABLE-SCENE COUNT (n_usable_scenes) is still computed - a scene
     counts as usable if its per-scene clean fraction clears
     SCENE_CLEAR_THRESH - but it is now DIAGNOSTIC ONLY. It is not the
     point-level gate and not the sample_weight (see points 4/5).

  4. POINT-LEVEL GATE. Minimal, not quality-based: a point is only
     rejected if it has literally zero valid pixels anywhere in the whole
     patch across the whole time series (a data-existence check - there's
     nothing to compute a mean from). Every point with at least 1 valid
     pixel is kept. This replaces an earlier MIN_USABLE_SCENES=3 hard
     floor that excluded roughly a third of all points on quality
     grounds - excluding entire points wasn't compatible with needing
     every observation available for train/val/test and spatial-block CV.

  5. SAMPLE WEIGHT = n_valid_pixelobs, the total count of clear
     pixel-OBSERVATIONS across BOTH time and space (sum of the pixel-level
     mask over every scene and every pixel), replacing an earlier design
     based on n_valid_pixels (0-25, "was each pixel ever clear at least
     once"). n_valid_pixels turned out to saturate almost immediately -
     with enough scenes per point, nearly every pixel gets clear at least
     once somewhere, so it sits at or near 25 for the vast majority of
     points regardless of whether each pixel got 1 lucky look or 15
     solid ones - effectively no discriminating power as a weight.
     n_valid_pixelobs keeps the depth information n_valid_pixels lost:
     range 0 to n_scenes*25, directly reflecting how much real data
     actually fed the composite. No point is discarded on quality
     grounds any more - every point enters training, weighted this way.

  6. ADDITIONAL SPECTRAL INDICES, beyond NDVI, chosen for erosion
     relevance (motivated by Fernandez et al.'s own note that they used
     only NDVI and flagged other indices as worth testing):
       - SAVI (Soil-Adjusted Vegetation Index; Huete, 1988, Remote
         Sensing of Environment 25(3):295-309): corrects NDVI for soil
         brightness interference - directly relevant given Iceland's
         bright, sparsely-vegetated volcanic soils.
       - BSI (Bare Soil Index; Rikimaru, Roy & Miyatake, 2002, Tropical
         Ecology 43(1):39-47): targets bare-vs-vegetated ground directly,
         the core distinction erosion classes are built on.
       - NDMI (moisture index; Gao, 1996, Remote Sensing of Environment
         58(3):257-266): SWIR-based, soil moisture retention is
         mechanistically linked to erosion severity.
     All computed from the masked/composited bands (post steps 1-2), same
     as NDVI, using a small epsilon to avoid divide-by-zero.
"""

import os
import csv
import warnings
import numpy as np
from tqdm import tqdm

# -----------------------------
# PATHS
# -----------------------------
RAW_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\cubes_raw"
OUT_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\cubes_features"
REJECTED_LOG = os.path.join(OUT_DIR, "_rejected_low_quality.csv")

os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------
# CONFIG
# -----------------------------

# Inclusion list, matching Fernandez et al. (2023): dark area pixels,
# vegetation, not-vegetated/bare soil, unclassified. Cloud, cloud shadow,
# cirrus, snow, water, and no-data are excluded by omission.
CLEAR_CLASSES = np.array([2, 4, 5, 7], dtype=np.int16)

SCENE_CLEAR_THRESH = 0.15   # used only for the n_usable_scenes diagnostic now


def scale_sentinel(x):
    return x.astype(np.float32) / 10000.0


# -----------------------------
# PROCESS ONE POINT'S RAW CUBE
# -----------------------------
def process_cube(npz_file):
    data = np.load(npz_file, allow_pickle=True)

    globalid = str(data["globalid"]) if "globalid" in data else os.path.basename(npz_file)
    year = int(data["year"]) if "year" in data else None

    if "cube" not in data or "band_order" not in data:
        return {"globalid": globalid, "n_scenes": 0, "n_usable_scenes": 0,
                "reason": "malformed_cube_missing_keys"}

    cube = data["cube"]                              # (time, n_bands, 5, 5)
    band_order = [str(b) for b in data["band_order"]]

    if cube.ndim != 4:
        return {"globalid": globalid, "n_scenes": 0, "n_usable_scenes": 0,
                "reason": "malformed_cube_ndim"}

    n_time = cube.shape[0]

    crs = str(data["crs"]) if "crs" in data else None
    transform = data["transform"] if "transform" in data else None
    bounds = data["bounds"] if "bounds" in data else None

    scl_idx = band_order.index("SCL")
    SCL = cube[:, scl_idx].astype(np.int16)           # (time, 5, 5)

    # preserves extraction order, e.g. B02,B03,B04,B08,B05,B06,B07,B8A,B11,B12
    continuous_bands = [b for b in band_order if b != "SCL"]
    band_idx = {b: band_order.index(b) for b in continuous_bands}

    # -----------------------------
    # PIXEL-LEVEL MASK (step 1)
    # -----------------------------
    clear_mask = np.isin(SCL, CLEAR_CLASSES)           # (time, 5, 5) bool

    # -----------------------------
    # USABLE SCENE COUNT - diagnostic only (step 3). NOT the gate, NOT
    # the sample_weight any more - see docstring points 4/5.
    # -----------------------------
    SC_t = clear_mask.mean(axis=(1, 2))                 # (time,), one value per scene
    n_usable = int((SC_t >= SCENE_CLEAR_THRESH).sum())

    # -----------------------------
    # MASKED TEMPORAL COMPOSITE (step 2)
    # -----------------------------
    composite = {}
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        # All-NaN-slice warnings are expected here: a pixel with zero
        # clear observations across the whole series is a real, legitimate
        # outcome now tracked explicitly via pixel_valid below - not
        # something to suppress silently or treat as a bug.
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        for band in continuous_bands:
            arr = scale_sentinel(cube[:, band_idx[band]])      # (time, 5, 5)
            arr = np.where(clear_mask, arr, np.nan)
            composite[band] = np.nanmedian(arr, axis=0)         # (5, 5)

    # Spectral indices from the masked/composited bands. NDVI as before,
    # plus SAVI/BSI/NDMI for erosion relevance (see docstring, point 6).
    B02, B03 = composite.get("B02"), composite.get("B03")
    B04, B08 = composite.get("B04"), composite.get("B08")
    B11 = composite.get("B11")
    eps = 1e-6
    shape = composite[continuous_bands[0]].shape

    with np.errstate(invalid="ignore", divide="ignore"):
        if B08 is not None and B04 is not None:
            ndvi = (B08 - B04) / (B08 + B04 + eps)
        else:
            ndvi = np.full(shape, np.nan, dtype=np.float32)

        if B08 is not None and B04 is not None:
            L = 0.5  # standard SAVI soil-brightness correction factor (Huete, 1988)
            savi = ((B08 - B04) / (B08 + B04 + L + eps)) * (1 + L)
        else:
            savi = np.full(shape, np.nan, dtype=np.float32)

        if B11 is not None and B04 is not None and B08 is not None and B02 is not None:
            bsi = ((B11 + B04) - (B08 + B02)) / ((B11 + B04) + (B08 + B02) + eps)
        else:
            bsi = np.full(shape, np.nan, dtype=np.float32)

        if B08 is not None and B11 is not None:
            ndmi = (B08 - B11) / (B08 + B11 + eps)
        else:
            ndmi = np.full(shape, np.nan, dtype=np.float32)

    index_names = ["NDVI", "SAVI", "BSI", "NDMI"]
    index_arrays = [ndvi, savi, bsi, ndmi]

    feature_order = continuous_bands + index_names
    features = np.stack(
        [composite[b] for b in continuous_bands] + index_arrays, axis=0
    ).astype(np.float32)

    # Pixels with zero clear observations across the whole series are
    # genuinely NaN after nanmedian - that's real "no data", not a value
    # to be papered over. Keep features as NaN (not 0.0 - a fabricated
    # 0.0 reflectance is a specific wrong value, not a missing-data flag)
    # and save an explicit per-pixel validity mask alongside it, so any
    # downstream step uses nanmean/nanstd deliberately instead of
    # unknowingly averaging in fake zeros.
    pixel_valid = ~np.isnan(features[0])   # any one band's NaN pattern represents
                                            # all bands, since they share clear_mask
    n_valid_pixels = int(pixel_valid.sum())
    n_invalid_pixels = int((~pixel_valid).sum())

    # PRIMARY SAMPLE WEIGHT: total clear pixel-OBSERVATIONS across BOTH
    # time and space (sum of clear_mask over every scene AND every
    # pixel), not just "was each pixel ever clear at least once".
    # n_valid_pixels saturates almost immediately - with enough scenes in
    # the series, nearly every pixel gets clear at least once somewhere,
    # so n_valid_pixels sits at or near 25 for the vast majority of
    # points regardless of whether each pixel got 1 lucky look or 15
    # solid ones. n_valid_pixelobs keeps that depth information: a point
    # with many scenes at high per-scene coverage scores far higher than
    # a point with few scenes at low coverage, even if both reach
    # n_valid_pixels == 25. Range: 0 to n_scenes * 25.
    n_valid_pixelobs = int(clear_mask.sum())

    # -----------------------------
    # POINT-LEVEL GATE (minimal) - a point is only rejected outright if
    # it has ZERO real data anywhere in the whole patch across the whole
    # time series (nanmean would be undefined, not just low-confidence).
    # This is a data-existence check, not a quality judgment - everything
    # above zero is kept and weighted by n_valid_pixelobs downstream.
    # -----------------------------
    if n_valid_pixels == 0:
        return {"globalid": globalid, "n_scenes": n_time, "n_usable_scenes": n_usable,
                "reason": "zero_valid_pixels"}

    # -----------------------------
    # SAVE
    # -----------------------------
    out_file = os.path.join(OUT_DIR, os.path.basename(npz_file))
    np.savez_compressed(
        out_file,
        features=features,                # (n_continuous_bands + 4, 5, 5) - may contain NaN
        feature_order=np.array(feature_order),
        pixel_valid=pixel_valid,          # (5, 5) bool - False where all obs were masked
        n_valid_pixelobs=n_valid_pixelobs,  # PRIMARY sample_weight basis (see above)
        n_valid_pixels=n_valid_pixels,    # diagnostic only now - saturates too fast to weight by
        n_invalid_pixels=n_invalid_pixels,
        n_usable_scenes=n_usable,         # diagnostic only now, not the gate/weight
        n_scenes=int(n_time),
        globalid=globalid,
        year=year,
        crs=crs,
        transform=transform,
        bounds=bounds,
    )
    return None


# -----------------------------
# RUN
# -----------------------------
def main():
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
                              "n_usable_scenes": "", "reason": f"exception: {e!r}"})

    if rejected:
        with open(REJECTED_LOG, "w", newline="") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["globalid", "n_scenes", "n_usable_scenes", "reason"]
            )
            writer.writeheader()
            writer.writerows(rejected)

    from collections import Counter
    reason_counts = Counter(r.get("reason", "") for r in rejected)

    print(f"DONE. Accepted: {n_accepted}. Rejected: {len(rejected)} "
          f"(gate=zero_valid_pixels only; scene_clear_thresh={SCENE_CLEAR_THRESH} "
          f"[diagnostic only]) -> see {REJECTED_LOG}")
    if reason_counts:
        print("Rejection reason breakdown:")
        for reason, count in reason_counts.most_common():
            print(f"  {reason}: {count}")


if __name__ == "__main__":
    main()