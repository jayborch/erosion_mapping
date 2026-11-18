"""
run_rf6class_inference_per_tile.py — run the trained RF model over every
wall-to-wall feature tile, writing a hard-class raster, a full 6-class
probability raster, and (optionally) an ORDINAL-AWARE aleatoric/
epistemic uncertainty decomposition per tile.

Probabilities (not just hard class) are needed downstream by
build_final_maps.py to compute:
  - erosion_index: expected value under the ordinal class labels,
    sum(i * P(class i)) - a continuous severity surface, not a hard bucket
  - entropy: normalized Shannon entropy of the 6-class distribution, as
    a per-pixel confidence/uncertainty measure

Uncertainty decomposition (new, optional via WRITE_UNCERTAINTY below)
implements the "ord-var" measure from:

    Haas, S., & Hullermeier, E. (2026). Aleatoric and Epistemic
    Uncertainty Measures for Ordinal Classification through Binary
    Reduction. Machine Learning, 115(3).

which was that paper's own best-performing measure overall for error
detection (balancing exact-hit-rate and minimized error distance),
citation and full method description above. It differs from a plain
entropy-based decomposition (Shaker & Hullermeier 2020, our earlier
implementation) in two ways: (1) it is ORDINAL-AWARE, i.e. it takes
class distance into account rather than treating the 6 classes as an
unordered set, and (2) it works via order-consistent split (OCS) binary
reduction rather than directly on the 6-class distribution.

OCS reduction, concretely: for K=6 ordinal classes (0..5), define K-1=5
binary "threshold" classifiers, one per split point k=0..4, where
h^(<=k) asks "does the true class exceed k?":

    q_m(k) = P(class > k | tree m) = sum_{i=k+1}^{5} p_m(i)

For a Bernoulli variable with P(1)=q, variance is q(1-q) - this is the
binary variance measure used at each split. Per split k, aleatoric/
total/epistemic uncertainty are computed exactly as in a standard
ensemble variance decomposition (Depeweg et al. 2018), just applied to
the derived binary distribution instead of the raw 6-class one:

    AU^(k) = (1/M) * sum_m q_m(k)*(1-q_m(k))        mean of per-tree binary variances
    TU^(k) = q_bar(k) * (1 - q_bar(k))               binary variance of the mean, q_bar = (1/M) sum_m q_m(k)
    EU^(k) = TU^(k) - AU^(k)

The overall ordinal-aware measures sum across all K-1 splits (Haas &
Hullermeier eq. 16):

    AU_ord = sum_k AU^(k),  TU_ord = sum_k TU^(k),  EU_ord = sum_k EU^(k)

Same streaming-accumulation principle as before applies: q_m(k) and
q_m(k)*(1-q_m(k)) are both computable per tree from that tree's own
probability vector, accumulated into small running sums (shape
(n_valid, K-1) instead of a scalar), and discarded - no per-tree
storage, O(n_valid x (K-1)) peak memory instead of O(M x n_valid x K).

Band order note: bands 1-8 in each feature tile are R,G,B,NIR,NIR8A,NDVI,
elevation,slope - same order as FEATURE_COLS in train_rf_model.py (labels
differ, e.g. S2_R_mean vs S2_B04_mean, but sklearn predicts positionally,
so what matters is order, which matches). Band 9 (DATA_SOURCE) is
metadata, excluded from prediction, used only to mask gap pixels.
"""

import os
import glob
import numpy as np
import rasterio
import joblib
from tqdm import tqdm

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

MODEL_PATH = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\model\rf_model_6class_fernandez8feat_DEPLOYMENT_ALLDATA_wnone.joblib"

FEATURE_TILES_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\pc_inference_tiles"
PREDICTION_TILES_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\predictions\prediction_tiles_rf6class"

N_FEATURE_BANDS = 8
DATA_SOURCE_BAND = 9
N_CLASSES = 6
N_SPLITS = N_CLASSES - 1  # OCS binary splits: k = 0..4, "does class exceed k?"

CLASS_NODATA = 255           # uint8 - safely outside the real 0-5 class range
PROBA_NODATA = -9999.0       # must match build_final_maps.py's PROBA_NODATA
UNCERTAINTY_NODATA = -9999.0 # same convention, separate constant for clarity at call sites

# Toggle: compute the ordinal-aware OCS-variance decomposition (ord-var,
# Haas & Hullermeier 2026) via streaming accumulation (see docstring
# above). Adds one extra pass over each tree's predict_proba per tile
# (roughly doubles this script's runtime, same cost profile as the
# earlier entropy-based full-method implementation - see project
# history for why a plain entropy-based decomposition was replaced with
# this ordinal-aware measure, and why an even earlier raw-vote-count
# approximation was abandoned entirely: with tree count M fixed and
# identical at every pixel, its epistemic term collapsed to a
# near-constant value carrying almost no per-pixel signal). Set False
# for a faster class/proba-only run.
WRITE_UNCERTAINTY = True

os.makedirs(PREDICTION_TILES_DIR, exist_ok=True)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

print(f"Loading model: {MODEL_PATH}")
model = joblib.load(MODEL_PATH)
print(f"Model expects {model.n_features_in_} features, classes: {list(model.classes_)}")
print(f"Model has {model.n_estimators} trees (M)")

if model.n_features_in_ != N_FEATURE_BANDS:
    raise ValueError(
        f"Model expects {model.n_features_in_} features but this script is "
        f"configured for {N_FEATURE_BANDS} - check MODEL_PATH / N_FEATURE_BANDS."
    )
if len(model.classes_) != N_CLASSES:
    raise ValueError(
        f"Model has {len(model.classes_)} classes but N_CLASSES={N_CLASSES} - "
        f"update N_CLASSES to match, or this and build_final_maps.py will "
        f"disagree on probability band count."
    )
# predict_proba's column order follows model.classes_ - confirm it's the
# expected 0..5 in order, since erosion_index below AND the OCS split
# logic here both assume proba band i == class i (OCS splits require
# the classes to be in true ordinal order along the array axis).
if not np.array_equal(model.classes_, np.arange(N_CLASSES)):
    raise ValueError(
        f"model.classes_ = {list(model.classes_)}, not [0,1,2,3,4,5] in order - "
        f"erosion_index and the OCS ordinal decomposition both assume proba "
        f"band i == class i, i.e. classes in true ordinal sequence. Either the "
        f"classes are out of order or non-consecutive; check before proceeding."
    )

# --------------------------------------------------
# FIND TILES
# --------------------------------------------------

tile_paths = sorted(glob.glob(os.path.join(FEATURE_TILES_DIR, "*.tif")))
print(f"Found {len(tile_paths)} feature tiles in {FEATURE_TILES_DIR}")
if not tile_paths:
    raise RuntimeError(f"No .tif tiles found in {FEATURE_TILES_DIR}.")

with rasterio.open(tile_paths[0]) as src:
    print(f"\nBand order in {os.path.basename(tile_paths[0])}: {src.descriptions}")
    if src.count != N_FEATURE_BANDS + 1:
        raise ValueError(
            f"Tile has {src.count} bands, expected {N_FEATURE_BANDS + 1} "
            f"({N_FEATURE_BANDS} features + DATA_SOURCE)."
        )

# --------------------------------------------------
# PREDICT, ONE TILE AT A TIME
# --------------------------------------------------

n_written = 0
n_skipped_empty = 0
n_epistemic_negative_clipped = 0

for tile_path in tqdm(tile_paths, desc="Predicting"):
    tile_name = os.path.splitext(os.path.basename(tile_path))[0]

    with rasterio.open(tile_path) as src:
        features = src.read(list(range(1, N_FEATURE_BANDS + 1))).astype(np.float32)  # (8,H,W)
        data_source = src.read(DATA_SOURCE_BAND)
        profile = src.profile

    H, W = features.shape[1], features.shape[2]
    features_flat = features.reshape(N_FEATURE_BANDS, -1).T   # (H*W, 8)
    data_source_flat = data_source.reshape(-1)

    valid_mask = ~np.isnan(features_flat).any(axis=1) & (data_source_flat == 0)

    class_flat = np.full(H * W, CLASS_NODATA, dtype=np.uint8)
    proba_flat = np.full((N_CLASSES, H * W), PROBA_NODATA, dtype=np.float32)

    total_flat = np.full(H * W, UNCERTAINTY_NODATA, dtype=np.float32)
    aleatoric_flat = np.full(H * W, UNCERTAINTY_NODATA, dtype=np.float32)
    epistemic_flat = np.full(H * W, UNCERTAINTY_NODATA, dtype=np.float32)

    if valid_mask.sum() == 0:
        n_skipped_empty += 1
    else:
        X_valid = features_flat[valid_mask]
        proba_valid = model.predict_proba(X_valid).astype(np.float32)  # (n_valid, 6)
        class_valid = np.argmax(proba_valid, axis=1).astype(np.uint8)

        class_flat[valid_mask] = class_valid
        for c in range(N_CLASSES):
            proba_flat[c][valid_mask] = proba_valid[:, c]

        if WRITE_UNCERTAINTY:
            # Streaming accumulation across trees, OCS-variance version.
            # sum_q:   running sum of each tree's q_m(k) = P(class > k)
            #          for each split k -> divided by M gives q_bar(k),
            #          used for TU^(k) = q_bar(k)*(1-q_bar(k))
            # sum_V:   running sum of each tree's own binary variance
            #          q_m(k)*(1-q_m(k)) at each split -> divided by M
            #          gives AU^(k)
            # Both accumulators have shape (n_valid, N_SPLITS), not
            # (n_valid, N_CLASSES) - one value per binary threshold split,
            # not per class.
            n_valid = X_valid.shape[0]
            sum_q = np.zeros((n_valid, N_SPLITS), dtype=np.float64)
            sum_V = np.zeros((n_valid, N_SPLITS), dtype=np.float64)

            for tree in model.estimators_:
                tree_proba = tree.predict_proba(X_valid).astype(np.float64)  # (n_valid, 6)
                # q_m(k) = P(class > k) = 1 - cumulative P(class <= k)
                # cumsum along class axis, take first N_SPLITS columns
                # (k=0..4; k=5 would be "class > 5", always 0, excluded)
                cum_proba = np.cumsum(tree_proba, axis=1)           # (n_valid, 6)
                q_m = 1.0 - cum_proba[:, :N_SPLITS]                  # (n_valid, 5)
                q_m = np.clip(q_m, 0.0, 1.0)  # guard tiny float roundoff outside [0,1]

                sum_q += q_m
                sum_V += q_m * (1.0 - q_m)
                # tree_proba, cum_proba, q_m all discarded here - never
                # retained across the loop, so peak memory stays
                # O(n_valid x N_SPLITS), not O(M x n_valid x N_CLASSES)

            M = model.n_estimators
            q_bar = sum_q / M                                # (n_valid, N_SPLITS)
            TU_per_split = q_bar * (1.0 - q_bar)              # (n_valid, N_SPLITS)
            AU_per_split = sum_V / M                          # (n_valid, N_SPLITS)
            EU_per_split = TU_per_split - AU_per_split        # (n_valid, N_SPLITS)

            # Overall ordinal-aware measures: sum across all N_SPLITS
            # binary threshold splits (Haas & Hullermeier eq. 16)
            H_total = TU_per_split.sum(axis=1)
            H_aleatoric = AU_per_split.sum(axis=1)
            H_epistemic = EU_per_split.sum(axis=1)

            # EU^(k) = TU^(k) - AU^(k) should be >= 0 per split
            # analytically (variance of a mean cannot exceed mean of
            # variances - Jensen's inequality for the concave part of
            # the binary-variance functional); float roundoff can push
            # it slightly negative near zero - clip and count as QA.
            neg_mask = H_epistemic < 0
            if neg_mask.any():
                n_epistemic_negative_clipped += int(neg_mask.sum())
                H_epistemic = np.clip(H_epistemic, 0.0, None)

            total_flat[valid_mask] = H_total.astype(np.float32)
            aleatoric_flat[valid_mask] = H_aleatoric.astype(np.float32)
            epistemic_flat[valid_mask] = H_epistemic.astype(np.float32)

    class_grid = class_flat.reshape(H, W)
    proba_grid = proba_flat.reshape(N_CLASSES, H, W)

    class_profile = profile.copy()
    class_profile.update(count=1, dtype="uint8", nodata=CLASS_NODATA, compress="lzw")
    class_path = os.path.join(PREDICTION_TILES_DIR, f"{tile_name}_class.tif")
    with rasterio.open(class_path, "w", **class_profile) as dst:
        dst.write(class_grid, 1)
        dst.set_band_description(1, "rof_adal_s_predicted")

    proba_profile = profile.copy()
    proba_profile.update(count=N_CLASSES, dtype="float32", nodata=PROBA_NODATA, compress="lzw")
    proba_path = os.path.join(PREDICTION_TILES_DIR, f"{tile_name}_proba.tif")
    with rasterio.open(proba_path, "w", **proba_profile) as dst:
        for c in range(N_CLASSES):
            dst.write(proba_grid[c], c + 1)
            dst.set_band_description(c + 1, f"P(class_{c})")

    if WRITE_UNCERTAINTY:
        unc_profile = profile.copy()
        unc_profile.update(count=1, dtype="float32", nodata=UNCERTAINTY_NODATA, compress="lzw")

        for suffix, flat_arr in [
            ("total_uncertainty_ordvar", total_flat),
            ("aleatoric_ordvar", aleatoric_flat),
            ("epistemic_ordvar", epistemic_flat),
        ]:
            grid = flat_arr.reshape(H, W)
            out_path = os.path.join(PREDICTION_TILES_DIR, f"{tile_name}_{suffix}.tif")
            with rasterio.open(out_path, "w", **unc_profile) as dst:
                dst.write(grid, 1)
                dst.set_band_description(1, suffix)

    n_written += 1

print(f"\nDONE. {n_written} tile sets written to {PREDICTION_TILES_DIR}")
print(f"  Outputs per tile: class, proba" + (", total_uncertainty_ordvar, aleatoric_ordvar, epistemic_ordvar" if WRITE_UNCERTAINTY else ""))
print(f"Tiles with zero valid pixels: {n_skipped_empty}")
if WRITE_UNCERTAINTY:
    print(f"Pixels with epistemic uncertainty clipped from small negative to 0 (roundoff): {n_epistemic_negative_clipped}")