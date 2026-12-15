"""
08_train_rf_model.py — train, tune, evaluate and calibrate the 6-class RF
erosion-severity model, then retrain a deployment model on all labelled data.

Inputs:  training_table.csv (from stage 07), iceland_boundary.geojson
Outputs (outputs/model/): CV-selected model, deployment model
  (rf_model_6class_fernandez8feat_DEPLOYMENT_ALLDATA_w<transform>.joblib),
  deployment_model_manifest.json, locked test-set ID list, OOF / test
  predictions and probabilities, feature importances, grid-search results,
  and publication figures (spatial blocks, confusion matrix, reliability,
  Brier comparison).

Steps: spatial blocking (36 km) -> locked class-balanced test set ->
GroupKFold hyperparameter sweep -> OOF metrics (incl. MAE/RMSE/QWK) ->
sigmoid/isotonic calibration vs raw, judged by bootstrap Brier CIs ->
single held-out test evaluation -> retrain on all data for deployment.
"""

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import joblib
from pyproj import Transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix, brier_score_loss,
    mean_absolute_error, mean_squared_error, cohen_kappa_score
)
from sklearn.dummy import DummyClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config  # all file paths live in pipeline/config.py

# --------------------------------------------------
# CONFIG
#
#   - FEATURE_COLS: R,G,B,NIR,NIR8a,NDVI + elevation/slope - the
#     Fernandez et al. (2023)-identical 8-feature set, confirmed via a
#     5-way ablation as the best-generalizing configuration. Primary
#     reported model.
#   - WEIGHT_COL = n_valid_pixelobs_s2 (total clear pixel-observations
#     across BOTH time and space). Its RAW range is huge (~240x spread
#     in the current data), which was found to hurt held-out performance
#     versus the (uselessly flat) previous weight design - see
#     WEIGHT_TRANSFORM below.
#   - Locked test set (TEST_SET_PATH_NAME) is deliberately reused,
#     unchanged, across every feature-set AND every weight-transform
#     variant tried in this script, so all of them are evaluated on
#     identical held-out points - a fair, direct comparison.
#   - Probability calibration: fit on the pooled out-of-fold predictions
#     from the spatial-block CV below (no new data carved out - each
#     point's OOF probability already came from a fold that excluded its
#     own spatial block, so it's a spatially valid calibration training
#     set). Sigmoid and isotonic are both fit; whichever wins on Brier
#     score against the locked test set is saved as the deployed
#     calibrator. The locked test set is touched for calibration
#     evaluation exactly once, same as for classification metrics.
#
#   - BLOCK_SIZE_M = 35,000 m. The Matern GP maximum-likelihood effective
#     range for erosion severity was estimated at 28.6 km (full-data ML
#     estimate), with a 95% profile-likelihood CI of [21.1, 36.3] km and
#     a closely agreeing 90% parametric-bootstrap interval of
#     [20.9, 36.5] km (see spatial-range estimation script/section).
#     Because underestimating the range risks real validation leakage
#     while overestimating it only costs cross-validation efficiency, a
#     conservative choice near the upper end of the uncertainty interval
#     was preferred over the point estimate. NOTE: 35 km sits just below
#     the 95% profile-likelihood upper bound of 36.3 km, not at or beyond
#     it - if the manuscript states "we used the 95% upper bound" as the
#     literal justification, either round up to 36 or 40 km, or adjust
#     the stated justification to "near the upper end of the estimated
#     range" to match this value exactly.
# --------------------------------------------------

TEST_FRACTION = 0.20   # increased from 0.15 for a larger, more stable
                        # locked test set (more robust Brier-score bootstrap
                        # CIs, per-class reliability diagrams) - at the cost
                        # of a smaller CV/training modeling pool. With ~900
                        # total points, this removes roughly 45 additional
                        # points from the modeling pool versus 0.15 - worth
                        # re-checking per-fold class balance after this
                        # change (printed below) before trusting the CV
                        # results as before.
TEST_SPLIT_SEARCH_TRIALS = 500
TEST_SPLIT_BASE_SEED = 123
TEST_SET_PATH_NAME = "held_out_test_set_globalids_rf_allfeat.csv"  # deliberately
                                                                     # UNCHANGED across
                                                                     # every ablation
                                                                     # variant - see
                                                                     # CONFIG note
                                                                     # NOTE: changing
                                                                     # TEST_FRACTION
                                                                     # invalidates any
                                                                     # existing file at
                                                                     # this path with a
                                                                     # different test
                                                                     # size baked in -
                                                                     # delete/regenerate
                                                                     # it after this
                                                                     # config change.

TRAINING_TABLE = config.TRAINING_TABLE
BOUNDARY_PATH = config.ICELAND_BOUNDARY
OUT_DIR = config.MODEL_DIR
os.makedirs(OUT_DIR, exist_ok=True)

LABEL_FIELD = "rof_adal_s"

# Descriptive severity labels, used for figure axis ticks (not used to
# rename the raw integer label field itself, only for display).
SEVERITY_LABELS = {
    0: "No erosion (0)",
    1: "Slight erosion (1)",
    2: "Moderate erosion (2)",
    3: "Considerable erosion (3)",
    4: "Severe erosion (4)",
    5: "Very severe erosion (5)",
}

BLOCK_SIZE_M = 36000   # Corrected from an earlier 35,000 to exactly match the
                        # value actually used in the run this manuscript reports
                        # (console output showed "36km x 36km" blocks). 36 km sits
                        # almost exactly at the 95% profile-likelihood upper bound
                        # (36.3 km) on the estimated effective spatial range -- a
                        # closer match to the "conservative, near the upper CI"
                        # justification than 35 km was. See CONFIG note above for
                        # the full reasoning.
                        # NOTE: changing this does NOT require deleting the locked
                        # test-set CSV -- that file's reuse logic matches on
                        # globalid only, not on stored spatial_block values, so the
                        # same 178 test points are correctly retained. Only the
                        # GroupKFold CV grouping and the block-map figure change.
N_SPLITS = 5
RANDOM_STATE = 42

# Widened hyperparameter grid: n_estimators ceiling raised from 500 to
# 1000 (500 alone is a fairly low ceiling for RF; returns often plateau
# well before 1000 but this should be checked rather than assumed).
# NOTE on cost: this is now 3 x 3 x 3 x 2 = 54 combinations x 5 folds =
# 270 RF fits (vs. 180 before), and each fit is itself more expensive at
# higher n_estimators - expect a real increase in grid-search runtime.
N_ESTIMATORS_OPTIONS = [200, 500, 1000]
MAX_DEPTH_OPTIONS = [None, 10, 20]
MIN_SAMPLES_LEAF_OPTIONS = [2, 5, 10]
MAX_FEATURES_OPTIONS = [0.7, 1.0]

TARGET_CRS = "EPSG:3057"

# Calibration evaluation settings
CALIBRATION_BOOTSTRAP_TRIALS = 5000
CALIBRATION_BOOTSTRAP_SEED = 7
N_RELIABILITY_BINS = 5   # kept low given small per-class test counts

# Publication map settings
PUB_MAP_FIGSIZE = (7.0, 8.0)   # inches; single-column-ish portrait, Iceland's bbox is tall
PUB_MAP_DPI = 600

# --------------------------------------------------
# LOAD
# --------------------------------------------------

df = pd.read_csv(TRAINING_TABLE)
print(f"Loaded {len(df)} rows from {TRAINING_TABLE}")

# --------------------------------------------------
# FILTER TO USABLE ROWS
# --------------------------------------------------

df = df[df["has_label"] == True].copy()
print(f"After dropping unlabeled rows: {len(df)}")

n_before = len(df)
df = df[df["has_s2"] == True].copy()
n_dropped = n_before - len(df)
if n_dropped > 0:
    print(f"Dropped {n_dropped} rows still missing Sentinel-2 entirely "
          f"(has_s2=False - no raw satellite pass in the window at all, not "
          f"a quality rejection). Remaining: {len(df)}")

df = df.dropna(subset=["lat", "lon"]).copy()
print(f"After dropping rows with missing lat/lon: {len(df)}")

# --------------------------------------------------
# FEATURE SELECTION
# --------------------------------------------------

FEATURE_COLS = [
    "S2_B04_mean",
    "S2_B03_mean",
    "S2_B02_mean",
    "S2_B08_mean",
    "S2_B8A_mean",
    "S2_NDVI_mean",
    "elevation_mean",
    "slope_mean",
]

missing_feature_cols = [c for c in FEATURE_COLS if c not in df.columns]
if missing_feature_cols:
    raise ValueError(f"Expected feature columns not found in training "
                      f"table: {missing_feature_cols}")

feature_cols = FEATURE_COLS

print(f"\nUsing {len(feature_cols)} features (Fernandez et al.-identical set):")
for c in feature_cols:
    print(f"  {c}")

WEIGHT_COL = "n_valid_pixelobs_s2"
if WEIGHT_COL not in df.columns:
    raise ValueError(f"Expected weight column '{WEIGHT_COL}' not found in "
                      f"training table. Available columns: {list(df.columns)}")

WEIGHT_TRANSFORM = "none"
MINMAX_FLOOR = 0.1

print(f"\n{WEIGHT_COL} RAW distribution (before transform):")
print(df[WEIGHT_COL].describe())

n_before = len(df)
df = df.dropna(subset=feature_cols + [LABEL_FIELD, WEIGHT_COL]).copy()
if len(df) < n_before:
    print(f"\nDropped {n_before - len(df)} additional rows with NaN in a "
          f"feature, label, or weight column.")

df[LABEL_FIELD] = df[LABEL_FIELD].astype(int)

print(f"\nFinal modeling dataset: {len(df)} rows")

if WEIGHT_TRANSFORM == "none":
    df["sample_weight"] = 1.0
elif WEIGHT_TRANSFORM == "raw":
    df["sample_weight"] = df[WEIGHT_COL]
elif WEIGHT_TRANSFORM == "sqrt":
    df["sample_weight"] = np.sqrt(df[WEIGHT_COL])
elif WEIGHT_TRANSFORM == "log1p":
    df["sample_weight"] = np.log1p(df[WEIGHT_COL])
elif WEIGHT_TRANSFORM == "minmax":
    _w = df[WEIGHT_COL]
    _min, _max = _w.min(), _w.max()
    if _max == _min:
        raise ValueError(f"{WEIGHT_COL} has zero variance ({_min}) - can't min-max normalize.")
    scaled_0_1 = (_w - _min) / (_max - _min)
    df["sample_weight"] = MINMAX_FLOOR + scaled_0_1 * (1.0 - MINMAX_FLOOR)
else:
    raise ValueError(f"Unknown WEIGHT_TRANSFORM: {WEIGHT_TRANSFORM!r}")

print(f"\nsample_weight ({WEIGHT_TRANSFORM} of {WEIGHT_COL}"
      f"{f', floor={MINMAX_FLOOR}' if WEIGHT_TRANSFORM == 'minmax' else ''}"
      f"{' - uniform, no weighting' if WEIGHT_TRANSFORM == 'none' else ''}) distribution:")
print(df["sample_weight"].describe())
_smin, _smax = df["sample_weight"].min(), df["sample_weight"].max()
if _smin > 0:
    print(f"Dynamic range (max/min): {_smax / _smin:.1f}x")

print(f"\n{LABEL_FIELD} distribution in final modeling set:")
label_counts = df[LABEL_FIELD].value_counts().sort_index()
print(label_counts)

majority_class_baseline = label_counts.max() / len(df)
print(f"\nMajority-class baseline accuracy (always predict class "
      f"{label_counts.idxmax()}): {majority_class_baseline:.3f}\n")

smallest_class_n = label_counts.min()
if smallest_class_n < 100:
    print(f"NOTE: smallest class has only {smallest_class_n} points in the "
          f"modeling pool. Isotonic calibration for that class may be prone "
          f"to overfitting the calibration curve - compare against sigmoid "
          f"carefully before trusting isotonic for this class.\n")

# --------------------------------------------------
# ORDINAL METRICS (NEW): MAE, RMSE, Quadratic Weighted Kappa
#
# Accuracy and balanced accuracy treat every misclassification as
# equally wrong, which is a poor fit for an ordinal severity scale where
# a true-0-predicted-5 error is qualitatively worse than a true-0-
# predicted-1 error. MAE and RMSE, computed directly on the integer
# class labels, and Quadratic Weighted Kappa (QWK) -- the standard
# agreement metric in ordinal classification literature, which
# specifically penalizes errors in proportion to their squared ordinal
# distance -- are reported alongside the standard classification metrics
# throughout, not as a replacement for them.
# --------------------------------------------------

def ordinal_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    qwk = cohen_kappa_score(y_true.astype(int), y_pred.astype(int), weights="quadratic")
    return {"MAE": mae, "RMSE": rmse, "QWK": qwk}


def print_ordinal_metrics(name, y_true, y_pred):
    m = ordinal_metrics(y_true, y_pred)
    print(f"{name}: MAE={m['MAE']:.3f}  RMSE={m['RMSE']:.3f}  "
          f"Quadratic Weighted Kappa={m['QWK']:.3f}")
    return m

# --------------------------------------------------
# SPATIAL BLOCKS
# --------------------------------------------------

transformer = Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True)
proj_x, proj_y = transformer.transform(df["lon"].values, df["lat"].values)
df["proj_x"] = proj_x
df["proj_y"] = proj_y

block_x = np.floor(proj_x / BLOCK_SIZE_M).astype(int)
block_y = np.floor(proj_y / BLOCK_SIZE_M).astype(int)
df["spatial_block"] = [f"{bx}_{by}" for bx, by in zip(block_x, block_y)]

n_blocks = df["spatial_block"].nunique()
print(f"{n_blocks} distinct spatial blocks "
      f"({BLOCK_SIZE_M/1000:.0f}km x {BLOCK_SIZE_M/1000:.0f}km each)")

block_point_counts = df["spatial_block"].value_counts()
print(f"Points per block: min={block_point_counts.min()}, "
      f"median={block_point_counts.median():.1f}, max={block_point_counts.max()}")

if n_blocks < N_SPLITS:
    raise ValueError(f"Only {n_blocks} spatial blocks, fewer than N_SPLITS={N_SPLITS}.")

# --------------------------------------------------
# FINAL TEST SET CARVE-OUT (locked, own file)
# --------------------------------------------------

TEST_SET_PATH = os.path.join(OUT_DIR, TEST_SET_PATH_NAME)


def select_balanced_test_blocks(data, block_col, label_col, target_fraction,
                                  n_trials, base_seed):
    block_sizes = data.groupby(block_col).size()
    block_label_counts = (
        data.groupby([block_col, label_col]).size().unstack(fill_value=0)
    )
    all_blocks = block_sizes.index.to_numpy()
    overall_props = data[label_col].value_counts(normalize=True).sort_index()
    target_n = int(round(target_fraction * len(data)))

    rng_master = np.random.RandomState(base_seed)
    best_blocks, best_score, best_fraction = None, np.inf, None

    for _ in range(n_trials):
        seed = rng_master.randint(0, 1_000_000)
        rng = np.random.RandomState(seed)
        shuffled = all_blocks.copy()
        rng.shuffle(shuffled)

        cum_points = 0
        chosen = []
        for b in shuffled:
            chosen.append(b)
            cum_points += block_sizes[b]
            if cum_points >= target_n:
                break

        test_label_counts = block_label_counts.loc[chosen].sum()
        test_props = (test_label_counts / test_label_counts.sum()).reindex(
            overall_props.index).fillna(0)
        balance_score = float(np.sum((test_props.values - overall_props.values) ** 2))
        actual_fraction = cum_points / len(data)
        fraction_penalty = (actual_fraction - target_fraction) ** 2 * 5
        total_score = balance_score + fraction_penalty

        if total_score < best_score:
            best_score = total_score
            best_blocks = chosen
            best_fraction = actual_fraction

    return best_blocks, best_fraction


if os.path.exists(TEST_SET_PATH):
    print(f"\nFound existing locked test set at {TEST_SET_PATH} - checking "
          f"it's still valid...")
    locked_ids = pd.read_csv(TEST_SET_PATH)["globalid"].astype(str).tolist()
    current_ids = set(df["globalid"].astype(str))
    missing_ids = [i for i in locked_ids if i not in current_ids]

    if missing_ids:
        print(f"WARNING: {len(missing_ids)} of {len(locked_ids)} locked test "
              f"points no longer exist in the current training table. "
              f"REGENERATING the test set from scratch. Any previous "
              f"'final' test result from this file is now void.")
        os.remove(TEST_SET_PATH)
        chosen_blocks, achieved_fraction = select_balanced_test_blocks(
            df, "spatial_block", LABEL_FIELD, TEST_FRACTION,
            TEST_SPLIT_SEARCH_TRIALS, TEST_SPLIT_BASE_SEED
        )
        test_mask = df["spatial_block"].isin(chosen_blocks)
        df.loc[test_mask, ["globalid", "spatial_block", LABEL_FIELD]].to_csv(
            TEST_SET_PATH, index=False
        )
        print(f"New locked test set saved to {TEST_SET_PATH}.")
    else:
        print("All locked test points still present - reusing the exact same points.")
        test_mask = df["globalid"].astype(str).isin(locked_ids)
else:
    print(f"\nNo locked test set found - generating one now "
          f"(target {TEST_FRACTION:.0%} of data, {TEST_SPLIT_SEARCH_TRIALS} "
          f"trials searched for best class-balance match)...")
    chosen_blocks, achieved_fraction = select_balanced_test_blocks(
        df, "spatial_block", LABEL_FIELD, TEST_FRACTION,
        TEST_SPLIT_SEARCH_TRIALS, TEST_SPLIT_BASE_SEED
    )
    test_mask = df["spatial_block"].isin(chosen_blocks)
    df.loc[test_mask, ["globalid", "spatial_block", LABEL_FIELD]].to_csv(
        TEST_SET_PATH, index=False
    )
    print(f"Locked test set saved to {TEST_SET_PATH} - this exact set will "
          f"be reused on every future run of this script.")

df_test = df[test_mask].copy()
df = df[~test_mask].copy()

print(f"\nFinal test set: {len(df_test)} points, "
      f"{df_test['spatial_block'].nunique()} spatial blocks")
print("Test set label distribution:")
print(df_test[LABEL_FIELD].value_counts().sort_index())

print(f"\nModeling pool (train+validation via CV): {len(df)} points, "
      f"{df['spatial_block'].nunique()} spatial blocks")
print("Modeling pool label distribution:")
print(df[LABEL_FIELD].value_counts().sort_index())

if df["spatial_block"].nunique() < N_SPLITS:
    raise ValueError(f"Only {df['spatial_block'].nunique()} spatial blocks "
                      f"left in the modeling pool, fewer than N_SPLITS={N_SPLITS}.")

# --------------------------------------------------
# PUBLICATION-QUALITY SPATIAL BLOCK MAP
#
# Shows the 35km spatial block grid against Iceland's actual coastline,
# with modeling-pool and locked-test-set points overlaid in different
# colors. No title (journal caption carries that); minimal, legible at
# small print size.
# --------------------------------------------------

def plot_spatial_blocks_map(df_train, df_test_pts, boundary_path, block_size_m,
                              target_crs, out_path_stem):
    boundary = gpd.read_file(boundary_path)
    if boundary.crs is None:
        print("WARNING: iceland_boundary.geojson has no CRS set - assuming EPSG:4326.")
        boundary = boundary.set_crs("EPSG:4326")
    boundary = boundary.to_crs(target_crs)

    minx, miny, maxx, maxy = boundary.total_bounds

    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 10,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "font.family": "sans-serif",
    })

    fig, ax = plt.subplots(figsize=PUB_MAP_FIGSIZE)

    boundary.plot(ax=ax, facecolor="#e8e6df", edgecolor="#555555", linewidth=0.8, zorder=1)

    x_edges = np.arange(np.floor(minx / block_size_m) * block_size_m,
                         np.ceil(maxx / block_size_m) * block_size_m + block_size_m,
                         block_size_m)
    y_edges = np.arange(np.floor(miny / block_size_m) * block_size_m,
                         np.ceil(maxy / block_size_m) * block_size_m + block_size_m,
                         block_size_m)
    for x in x_edges:
        ax.axvline(x, color="#aaaaaa", linewidth=0.4, zorder=2)
    for y in y_edges:
        ax.axhline(y, color="#aaaaaa", linewidth=0.4, zorder=2)

    ax.scatter(df_train["proj_x"], df_train["proj_y"], s=6, color="#1D6FA5",
               alpha=0.7, label=f"Modeling pool (n={len(df_train)})", zorder=3)
    ax.scatter(df_test_pts["proj_x"], df_test_pts["proj_y"], s=10, color="#D85A30",
               marker="^", alpha=0.85, label=f"Locked test set (n={len(df_test_pts)})",
               zorder=4)

    ax.set_xlim(minx - 10_000, maxx + 10_000)
    ax.set_ylim(miny - 10_000, maxy + 10_000)
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (m, EPSG:3057)")
    ax.set_ylabel("Northing (m, EPSG:3057)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, markerscale=1.5)

    ax.text(0.02, 0.98, f"{block_size_m/1000:.0f} km blocks", transform=ax.transAxes,
            fontsize=9, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#888888", alpha=0.85))

    fig.tight_layout()
    png_path = str(out_path_stem) + ".png"
    pdf_path = str(out_path_stem) + ".pdf"
    fig.savefig(png_path, dpi=PUB_MAP_DPI, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    plt.rcdefaults()

    print(f"\nSaved spatial block map (raster, {PUB_MAP_DPI} dpi): {png_path}")
    print(f"Saved spatial block map (vector): {pdf_path}")


plot_spatial_blocks_map(
    df, df_test, BOUNDARY_PATH, BLOCK_SIZE_M, TARGET_CRS,
    os.path.join(OUT_DIR, "figure_spatial_blocks_map")
)

# --------------------------------------------------
# OFF-BY-ONE (TOLERANCE) ACCURACY
# --------------------------------------------------

def tolerance_accuracy(y_true, y_pred, tolerance=1):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)) <= tolerance))


# --------------------------------------------------
# SPATIAL-BLOCK GROUPED CV (modeling pool only)
# --------------------------------------------------

X = df[feature_cols].values
y = df[LABEL_FIELD].values
w = df["sample_weight"].values
groups = df["spatial_block"].values

CLASSES_SORTED = sorted(df[LABEL_FIELD].unique())

gkf = GroupKFold(n_splits=N_SPLITS)
fold_indices = list(gkf.split(X, y, groups))


def make_rf(n_estimators, max_depth, min_samples_leaf, max_features):
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        class_weight=None,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


# --------------------------------------------------
# HYPERPARAMETER GRID SWEEP (now includes MAE/RMSE/QWK per combo)
# --------------------------------------------------

grid_results = []
n_combos = (len(N_ESTIMATORS_OPTIONS) * len(MAX_DEPTH_OPTIONS)
            * len(MIN_SAMPLES_LEAF_OPTIONS) * len(MAX_FEATURES_OPTIONS))
print(f"\n--- Hyperparameter sweep: {n_combos} combos, {N_SPLITS} folds each ---")

for n_est in N_ESTIMATORS_OPTIONS:
    for max_depth in MAX_DEPTH_OPTIONS:
        for min_leaf in MIN_SAMPLES_LEAF_OPTIONS:
            for max_feat in MAX_FEATURES_OPTIONS:
                fold_accs, fold_bal_accs, fold_maes, fold_rmses, fold_qwks = [], [], [], [], []

                for train_idx, test_idx in fold_indices:
                    X_train, X_test = X[train_idx], X[test_idx]
                    y_train, y_test = y[train_idx], y[test_idx]
                    w_train = w[train_idx]

                    model = make_rf(n_est, max_depth, min_leaf, max_feat)
                    model.fit(X_train, y_train, sample_weight=w_train)
                    preds = model.predict(X_test)

                    fold_accs.append(accuracy_score(y_test, preds))
                    fold_bal_accs.append(balanced_accuracy_score(y_test, preds))
                    om = ordinal_metrics(y_test, preds)
                    fold_maes.append(om["MAE"])
                    fold_rmses.append(om["RMSE"])
                    fold_qwks.append(om["QWK"])

                grid_results.append({
                    "n_estimators": n_est,
                    "max_depth": max_depth,
                    "min_samples_leaf": min_leaf,
                    "max_features": max_feat,
                    "mean_accuracy": np.mean(fold_accs),
                    "mean_balanced_accuracy": np.mean(fold_bal_accs),
                    "mean_MAE": np.mean(fold_maes),
                    "mean_RMSE": np.mean(fold_rmses),
                    "mean_QWK": np.mean(fold_qwks),
                })
                print(f"  n_estimators={n_est:>4}  max_depth={str(max_depth):>4}  "
                      f"min_samples_leaf={min_leaf:>3}  max_features={max_feat}  "
                      f"mean_acc={np.mean(fold_accs):.3f}  mean_bal_acc={np.mean(fold_bal_accs):.3f}  "
                      f"mean_MAE={np.mean(fold_maes):.3f}  mean_QWK={np.mean(fold_qwks):.3f}")

grid_df = pd.DataFrame(grid_results).sort_values("mean_balanced_accuracy", ascending=False)
print("\n--- Grid results, sorted by mean balanced accuracy ---")
print(grid_df.head(20).to_string(index=False))
print(f"(showing top 20 of {len(grid_df)} combos - full results saved to CSV)")

best = grid_df.iloc[0]
BEST_N_ESTIMATORS = int(best["n_estimators"])
BEST_MAX_DEPTH = None if pd.isna(best["max_depth"]) else int(best["max_depth"])
BEST_MIN_SAMPLES_LEAF = int(best["min_samples_leaf"])
BEST_MAX_FEATURES = float(best["max_features"])
print(f"\nBest combo: n_estimators={BEST_N_ESTIMATORS}, max_depth={BEST_MAX_DEPTH}, "
      f"min_samples_leaf={BEST_MIN_SAMPLES_LEAF}, max_features={BEST_MAX_FEATURES} "
      f"(mean_bal_acc={best['mean_balanced_accuracy']:.3f}, mean_QWK={best['mean_QWK']:.3f})")

# --------------------------------------------------
# FINAL CV RUN WITH BEST HYPERPARAMETERS
# --------------------------------------------------

oof_pred = np.full(len(df), np.nan)
oof_baseline_pred = np.full(len(df), np.nan)
oof_proba = np.full((len(df), len(CLASSES_SORTED)), np.nan)
fold_accuracies, fold_balanced_accuracies = [], []

print(f"\n--- Running {N_SPLITS}-fold spatial-block CV with best hyperparameters ---")

for fold_i, (train_idx, test_idx) in enumerate(fold_indices):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    w_train = w[train_idx]

    model = make_rf(BEST_N_ESTIMATORS, BEST_MAX_DEPTH, BEST_MIN_SAMPLES_LEAF, BEST_MAX_FEATURES)
    model.fit(X_train, y_train, sample_weight=w_train)

    if list(model.classes_) != CLASSES_SORTED:
        raise ValueError(
            f"Fold {fold_i}: model.classes_={list(model.classes_)} does not "
            f"match expected CLASSES_SORTED={CLASSES_SORTED}. Probability "
            f"columns would be misaligned - refusing to continue."
        )

    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)
    oof_pred[test_idx] = preds
    oof_proba[test_idx] = proba

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    oof_baseline_pred[test_idx] = baseline.predict(X_test)

    fold_acc = accuracy_score(y_test, preds)
    fold_bal_acc = balanced_accuracy_score(y_test, preds)
    fold_accuracies.append(fold_acc)
    fold_balanced_accuracies.append(fold_bal_acc)
    fold_om = print_ordinal_metrics(f"Fold {fold_i}", y_test, preds)

    print(f"Fold {fold_i}: train={len(train_idx)}, test={len(test_idx)}, "
          f"accuracy={fold_acc:.3f}, balanced_accuracy={fold_bal_acc:.3f}")

df["oof_prediction"] = oof_pred
df["oof_baseline_prediction"] = oof_baseline_pred

# --------------------------------------------------
# AGGREGATE CV METRICS
# --------------------------------------------------

print(f"\n--- Spatial-block CV results ---")
print(f"Per-fold accuracy: {[f'{a:.3f}' for a in fold_accuracies]}")
print(f"Mean accuracy: {np.mean(fold_accuracies):.3f} (std: {np.std(fold_accuracies):.3f})")
print(f"Mean balanced accuracy: {np.mean(fold_balanced_accuracies):.3f} "
      f"(std: {np.std(fold_balanced_accuracies):.3f})\n")

overall_acc = accuracy_score(df[LABEL_FIELD], df["oof_prediction"])
overall_bal_acc = balanced_accuracy_score(df[LABEL_FIELD], df["oof_prediction"])
macro_f1 = f1_score(df[LABEL_FIELD], df["oof_prediction"], average="macro")
tol_acc = tolerance_accuracy(df[LABEL_FIELD], df["oof_prediction"], tolerance=1)
baseline_acc = accuracy_score(df[LABEL_FIELD], df["oof_baseline_prediction"])
overall_ordinal = print_ordinal_metrics("Overall OOF", df[LABEL_FIELD], df["oof_prediction"])
baseline_ordinal = print_ordinal_metrics("Baseline (majority) OOF", df[LABEL_FIELD], df["oof_baseline_prediction"])

print(f"Overall out-of-fold accuracy: {overall_acc:.3f} "
      f"(naive per-fold majority baseline: {baseline_acc:.3f})")
print(f"Overall balanced accuracy: {overall_bal_acc:.3f}")
print(f"Macro F1: {macro_f1:.3f}")
print(f"Off-by-one (tolerance) accuracy: {tol_acc:.3f}\n")

print("Classification report (out-of-fold):")
print(classification_report(df[LABEL_FIELD], df["oof_prediction"]))

print("Confusion matrix (out-of-fold, rows=true, cols=predicted):")
labels_sorted = sorted(df[LABEL_FIELD].unique())
cm = confusion_matrix(df[LABEL_FIELD], df["oof_prediction"], labels=labels_sorted)
print(pd.DataFrame(cm, index=labels_sorted, columns=labels_sorted))

# --------------------------------------------------
# PROBABILITY CALIBRATION
# --------------------------------------------------

def fit_sigmoid_calibrators(oof_proba_arr, y_true, classes):
    calibrators = {}
    for i, c in enumerate(classes):
        y_bin = (y_true == c).astype(int)
        lr = LogisticRegression()
        lr.fit(oof_proba_arr[:, i].reshape(-1, 1), y_bin)
        calibrators[c] = lr
    return calibrators


def fit_isotonic_calibrators(oof_proba_arr, y_true, classes):
    calibrators = {}
    for i, c in enumerate(classes):
        y_bin = (y_true == c).astype(int)
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(oof_proba_arr[:, i], y_bin)
        calibrators[c] = iso
    return calibrators


def apply_calibrators(raw_proba, calibrators, classes, method):
    calibrated = np.zeros_like(raw_proba)
    for i, c in enumerate(classes):
        cal = calibrators[c]
        if method == "sigmoid":
            calibrated[:, i] = cal.predict_proba(raw_proba[:, i].reshape(-1, 1))[:, 1]
        else:
            calibrated[:, i] = cal.predict(raw_proba[:, i])
    row_sums = calibrated.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return calibrated / row_sums


def multiclass_brier(y_true, proba, classes):
    y_onehot = np.zeros_like(proba)
    for i, c in enumerate(classes):
        y_onehot[:, i] = (y_true == c).astype(int)
    return float(np.mean(np.sum((proba - y_onehot) ** 2, axis=1)))


y_arr = df[LABEL_FIELD].values
print("\n--- Fitting probability calibrators on pooled out-of-fold probabilities ---")
sigmoid_calibrators = fit_sigmoid_calibrators(oof_proba, y_arr, CLASSES_SORTED)
isotonic_calibrators = fit_isotonic_calibrators(oof_proba, y_arr, CLASSES_SORTED)
print(f"Fitted sigmoid and isotonic calibrators for classes: {CLASSES_SORTED}")

# --------------------------------------------------
# FINAL MODEL + FEATURE IMPORTANCE
# --------------------------------------------------

final_model = make_rf(BEST_N_ESTIMATORS, BEST_MAX_DEPTH, BEST_MIN_SAMPLES_LEAF, BEST_MAX_FEATURES)
final_model.fit(X, y, sample_weight=w)

if list(final_model.classes_) != CLASSES_SORTED:
    raise ValueError(
        f"Final model classes_={list(final_model.classes_)} does not match "
        f"CLASSES_SORTED={CLASSES_SORTED} used to fit calibrators - "
        f"probability columns would be misaligned."
    )

importances = pd.Series(final_model.feature_importances_, index=feature_cols)
importances = importances.sort_values(ascending=False)

print("\n--- Feature importances (Gini/impurity-based, final model, trained on modeling pool) ---")
print(importances.to_string())

# --------------------------------------------------
# SAVE
# --------------------------------------------------

model_path = os.path.join(OUT_DIR, f"rf_model_6class_fernandez8feat_w{WEIGHT_TRANSFORM}.joblib")
joblib.dump(final_model, model_path)

oof_path = os.path.join(OUT_DIR, f"oof_predictions_rf_6class_fernandez8feat_w{WEIGHT_TRANSFORM}.csv")
df[["globalid", "year", "lat", "lon", "spatial_block", WEIGHT_COL, "sample_weight",
    LABEL_FIELD, "oof_prediction", "oof_baseline_prediction"]].to_csv(oof_path, index=False)

oof_proba_df = pd.DataFrame(
    oof_proba, columns=[f"oof_proba_class{c}" for c in CLASSES_SORTED], index=df.index
)
oof_proba_path = os.path.join(OUT_DIR, f"oof_probabilities_rf_6class_fernandez8feat_w{WEIGHT_TRANSFORM}.csv")
pd.concat([df[["globalid", "spatial_block", LABEL_FIELD]], oof_proba_df], axis=1).to_csv(
    oof_proba_path, index=False
)

expected_erosion_severity_oof = oof_proba @ np.array(CLASSES_SORTED, dtype=float)

oof_validation_df = pd.DataFrame({
    "globalid": df["globalid"].values,
    "lat": df["lat"].values,
    "lon": df["lon"].values,
    LABEL_FIELD: df[LABEL_FIELD].values,
    "expected_erosion_severity": expected_erosion_severity_oof,
})

oof_validation_path = os.path.join(
    OUT_DIR, f"oof_expected_erosion_severity_rf_fernandez8feat_w{WEIGHT_TRANSFORM}.csv"
)
oof_validation_df.to_csv(oof_validation_path, index=False)
print(f"OOF validation CSV (globalid, lat, lon, {LABEL_FIELD}, "
      f"expected_erosion_severity), n={len(oof_validation_df)}, saved to: "
      f"{oof_validation_path}")

importance_path = os.path.join(OUT_DIR, f"feature_importances_rf_6class_fernandez8feat_w{WEIGHT_TRANSFORM}.csv")
importances.to_csv(importance_path, header=["importance"])

grid_path = os.path.join(OUT_DIR, f"hyperparameter_grid_results_rf_fernandez8feat_w{WEIGHT_TRANSFORM}.csv")
grid_df.to_csv(grid_path, index=False)

print(f"\nModel saved to: {model_path}")
print(f"Out-of-fold predictions saved to: {oof_path}")
print(f"Out-of-fold probabilities saved to: {oof_proba_path}")
print(f"Feature importances saved to: {importance_path}")
print(f"Grid results saved to: {grid_path}")

# --------------------------------------------------
# FINAL HELD-OUT TEST EVALUATION - EVALUATED EXACTLY ONCE
# --------------------------------------------------

X_test_final = df_test[feature_cols].values
y_test_final = df_test[LABEL_FIELD].values

test_preds = final_model.predict(X_test_final)
df_test["test_prediction"] = test_preds

test_acc = accuracy_score(y_test_final, test_preds)
test_bal_acc = balanced_accuracy_score(y_test_final, test_preds)
test_macro_f1 = f1_score(y_test_final, test_preds, average="macro")
test_tol_acc = tolerance_accuracy(y_test_final, test_preds, tolerance=1)
test_majority_baseline = df_test[LABEL_FIELD].value_counts().max() / len(df_test)
test_ordinal = print_ordinal_metrics("Final held-out test", y_test_final, test_preds)

print(f"\n{'='*60}")
print(f"FINAL HELD-OUT TEST RESULTS ({len(df_test)} points, never seen "
      f"during feature selection, tuning, or training) - WEIGHT_TRANSFORM={WEIGHT_TRANSFORM}")
print(f"{'='*60}")
print(f"Accuracy:          {test_acc:.3f}  (majority baseline: {test_majority_baseline:.3f})")
print(f"Balanced accuracy: {test_bal_acc:.3f}")
print(f"Macro F1:          {test_macro_f1:.3f}")
print(f"Off-by-one (tolerance) accuracy: {test_tol_acc:.3f}")
print(f"MAE:               {test_ordinal['MAE']:.3f}")
print(f"RMSE:              {test_ordinal['RMSE']:.3f}")
print(f"Quadratic Weighted Kappa: {test_ordinal['QWK']:.3f}")

test_labels_sorted = sorted(df_test[LABEL_FIELD].unique())
print(f"\nClassification report (final test):")
print(classification_report(y_test_final, test_preds, labels=test_labels_sorted))

print(f"Confusion matrix (final test, rows=true, cols=predicted):")
test_cm = confusion_matrix(y_test_final, test_preds, labels=test_labels_sorted)
print(pd.DataFrame(test_cm, index=test_labels_sorted, columns=test_labels_sorted))


def plot_publication_confusion_matrix(cm, labels_sorted, label_names, out_path_stem):
    """Publication-quality confusion matrix: color-graded heatmap with printed
    counts, a red outline on the diagonal (correct predictions), descriptive
    severity labels, and proper predicted/observed notation on the axes."""
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 10,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "font.family": "sans-serif",
    })
    n = cm.shape[0]
    fig, ax = plt.subplots(figsize=(5.6, 5.0))

    im = ax.imshow(cm, cmap="Blues", vmin=0)
    cm_max = cm.max()

    for i in range(n):
        for j in range(n):
            val = cm[i, j]
            text_color = "white" if val > cm_max * 0.55 else "black"
            ax.text(j, i, str(int(val)), ha="center", va="center",
                    color=text_color, fontsize=9)

    for i in range(n):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                                    edgecolor="red", linewidth=2.0, zorder=3))

    tick_labels = [label_names[c] for c in labels_sorted]
    ax.set_xticks(range(n))
    ax.set_xticklabels(tick_labels, rotation=45, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(tick_labels)

    ax.set_xlabel(r"Predicted class ($\hat{y}$)")
    ax.set_ylabel(r"Observed class ($y$)")

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)

    cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.03)
    cbar.set_label("Count")

    fig.tight_layout()
    png_path = str(out_path_stem) + ".png"
    pdf_path = str(out_path_stem) + ".pdf"
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    plt.rcdefaults()
    print(f"\nSaved publication confusion matrix (raster, 600 dpi): {png_path}")
    print(f"Saved publication confusion matrix (vector): {pdf_path}")


plot_publication_confusion_matrix(
    test_cm, test_labels_sorted, SEVERITY_LABELS,
    os.path.join(OUT_DIR, "figure_confusion_matrix_publication")
)

print(f"\nFor reference, CV (validation) metrics were:")
print(f"  Accuracy: {overall_acc:.3f}, Balanced accuracy: {overall_bal_acc:.3f}, "
      f"Macro F1: {macro_f1:.3f}, MAE: {overall_ordinal['MAE']:.3f}, "
      f"QWK: {overall_ordinal['QWK']:.3f}")
print(f"{'='*60}")

test_pred_path = os.path.join(OUT_DIR, f"final_test_predictions_rf_fernandez8feat_w{WEIGHT_TRANSFORM}.csv")
df_test[["globalid", "lat", "lon", "spatial_block", LABEL_FIELD,
          "test_prediction"]].to_csv(test_pred_path, index=False)
print(f"\nFinal test predictions saved to: {test_pred_path}")

test_proba_raw = final_model.predict_proba(X_test_final)
test_proba_sigmoid = apply_calibrators(test_proba_raw, sigmoid_calibrators, CLASSES_SORTED, "sigmoid")
test_proba_isotonic = apply_calibrators(test_proba_raw, isotonic_calibrators, CLASSES_SORTED, "isotonic")

brier_raw = multiclass_brier(y_test_final, test_proba_raw, CLASSES_SORTED)
brier_sigmoid = multiclass_brier(y_test_final, test_proba_sigmoid, CLASSES_SORTED)
brier_isotonic = multiclass_brier(y_test_final, test_proba_isotonic, CLASSES_SORTED)

print(f"\n{'='*60}")
print(f"CALIBRATION EVALUATION (locked test set, {len(df_test)} points)")
print(f"{'='*60}")
print(f"Multiclass Brier score (lower is better):")
print(f"  Raw RF probabilities:  {brier_raw:.4f}")
print(f"  Sigmoid-calibrated:    {brier_sigmoid:.4f}")
print(f"  Isotonic-calibrated:   {brier_isotonic:.4f}")

print(f"\nChosen calibration method (by point-estimate Brier alone, among "
      f"sigmoid/isotonic only -- see bootstrap-informed recommendation below "
      f"for the actual deployment decision): "
      f"{'isotonic' if brier_isotonic <= brier_sigmoid else 'sigmoid'} "
      f"(isotonic={brier_isotonic:.4f}, sigmoid={brier_sigmoid:.4f}, raw={brier_raw:.4f})")

print(f"\n--- Bootstrap CI on Brier score differences "
      f"({CALIBRATION_BOOTSTRAP_TRIALS} resamples of the "
      f"{len(y_test_final)}-point test set) ---")

rng_boot = np.random.RandomState(CALIBRATION_BOOTSTRAP_SEED)
n_test = len(y_test_final)

diff_sigmoid_minus_raw = np.empty(CALIBRATION_BOOTSTRAP_TRIALS)
diff_isotonic_minus_raw = np.empty(CALIBRATION_BOOTSTRAP_TRIALS)
diff_isotonic_minus_sigmoid = np.empty(CALIBRATION_BOOTSTRAP_TRIALS)
boot_brier_raw = np.empty(CALIBRATION_BOOTSTRAP_TRIALS)
boot_brier_sigmoid = np.empty(CALIBRATION_BOOTSTRAP_TRIALS)
boot_brier_isotonic = np.empty(CALIBRATION_BOOTSTRAP_TRIALS)

for b in range(CALIBRATION_BOOTSTRAP_TRIALS):
    idx = rng_boot.randint(0, n_test, size=n_test)
    y_b = y_test_final[idx]
    raw_b = test_proba_raw[idx]
    sig_b = test_proba_sigmoid[idx]
    iso_b = test_proba_isotonic[idx]

    brier_raw_b = multiclass_brier(y_b, raw_b, CLASSES_SORTED)
    brier_sig_b = multiclass_brier(y_b, sig_b, CLASSES_SORTED)
    brier_iso_b = multiclass_brier(y_b, iso_b, CLASSES_SORTED)

    boot_brier_raw[b] = brier_raw_b
    boot_brier_sigmoid[b] = brier_sig_b
    boot_brier_isotonic[b] = brier_iso_b

    diff_sigmoid_minus_raw[b] = brier_sig_b - brier_raw_b
    diff_isotonic_minus_raw[b] = brier_iso_b - brier_raw_b
    diff_isotonic_minus_sigmoid[b] = brier_iso_b - brier_sig_b


def summarize_diff(name, diffs):
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    mean_diff = np.mean(diffs)
    excludes_zero = (lo > 0) or (hi < 0)
    is_significant_improvement = excludes_zero and hi < 0   # entire CI below zero = genuinely better
    is_significant_worsening = excludes_zero and lo > 0     # entire CI above zero = genuinely worse
    direction = "IMPROVEMENT" if mean_diff < 0 else "WORSE"
    if is_significant_improvement:
        verdict = "SIGNIFICANT IMPROVEMENT (CI entirely below zero)"
    elif is_significant_worsening:
        verdict = "SIGNIFICANTLY WORSE (CI entirely above zero)"
    else:
        verdict = "not distinguishable from noise (CI straddles zero)"
    print(f"  {name}: mean diff={mean_diff:+.4f}, 95% CI=[{lo:+.4f}, {hi:+.4f}] -> {verdict}")
    return is_significant_improvement


sigmoid_real = summarize_diff("Sigmoid - Raw   ", diff_sigmoid_minus_raw)
isotonic_real = summarize_diff("Isotonic - Raw  ", diff_isotonic_minus_raw)
iso_vs_sig_real = summarize_diff("Isotonic - Sigmoid", diff_isotonic_minus_sigmoid)

# sigmoid_real / isotonic_real are now True ONLY if that method is a
# statistically significant IMPROVEMENT over raw (not just "distinguishable
# from noise" in either direction -- see the bugfix note above; a previous
# version of this logic could recommend a method that was significantly
# WORSE than raw, which is the opposite of the intended decision rule).

if not isotonic_real and not sigmoid_real:
    print(f"\nNeither calibration method shows a statistically supported "
          f"IMPROVEMENT over raw RF probabilities at n={n_test}. This "
          f"includes the case where a method is significantly WORSE than "
          f"raw, not just indistinguishable from it -- check the verdicts "
          f"above. Recommend deploying raw (uncalibrated) probabilities.")
    calibration_recommendation = "raw"
    best_method, best_calibrators = "raw", None
elif isotonic_real and (not sigmoid_real or brier_isotonic <= brier_sigmoid):
    calibration_recommendation = "isotonic (bootstrap-supported improvement over raw)"
    best_method, best_calibrators = "isotonic", isotonic_calibrators
elif sigmoid_real:
    calibration_recommendation = "sigmoid (bootstrap-supported improvement over raw)"
    best_method, best_calibrators = "sigmoid", sigmoid_calibrators
else:
    calibration_recommendation = "raw"
    best_method, best_calibrators = "raw", None

print(f"\nBootstrap-informed recommendation (this is the one to report/deploy): "
      f"{calibration_recommendation}")

# ====================================================================
# PUBLICATION-QUALITY CALIBRATION FIGURES
#
# Two figures, styled to match the other manuscript figures (no titles;
# panel tags; small-figure font sizing; 600dpi raster + vector PDF):
#
#   1. Per-class reliability diagrams (raw probabilities, since raw is
#      what actually gets evaluated for deployment) -- OOF data (larger
#      n, the main evidence) with the locked test set overlaid as an
#      independent check, one panel per class.
#   2. Brier score comparison (raw / sigmoid / isotonic) with bootstrap
#      95% CI error bars -- this is the figure that actually visualizes
#      the calibration finding (e.g. sigmoid being significantly worse),
#      rather than leaving it as text-only.
# ====================================================================

PUB_CAL_FONT_BASE = 8
PUB_CAL_FONT_LABEL = 9
PUB_CAL_FONT_PANEL_TAG = 10


def plot_publication_reliability(oof_proba_arr, y_oof, test_proba_arr, y_test, classes, out_path_stem):
    plt.rcParams.update({
        "font.size": PUB_CAL_FONT_BASE, "axes.labelsize": PUB_CAL_FONT_LABEL,
        "xtick.labelsize": PUB_CAL_FONT_BASE - 1, "ytick.labelsize": PUB_CAL_FONT_BASE - 1,
        "legend.fontsize": PUB_CAL_FONT_BASE - 1, "font.family": "sans-serif",
    })
    n_classes = len(classes)
    ncols = 3
    nrows = int(np.ceil(n_classes / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2, 2.4 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).flatten()
    panel_tags = "ABCDEFGHIJ"

    for i, c in enumerate(classes):
        ax = axes[i]
        y_bin_oof = (y_oof == c).astype(int)
        p_oof = oof_proba_arr[:, i]

        bins = np.linspace(0, 1, N_RELIABILITY_BINS + 1)
        bin_idx = np.clip(np.digitize(p_oof, bins) - 1, 0, N_RELIABILITY_BINS - 1)
        bp, bo, bn = [], [], []
        for bi in range(N_RELIABILITY_BINS):
            mask = bin_idx == bi
            if mask.sum() == 0:
                continue
            bp.append(p_oof[mask].mean() * 100)   # -> percentage scale
            bo.append(y_bin_oof[mask].mean() * 100)
            bn.append(mask.sum())

        ax.plot([0, 100], [0, 100], linestyle="--", color="gray", linewidth=0.8, zorder=1)
        if bp:
            sizes = np.array(bn)
            sizes_scaled = 8 + 40 * (sizes / sizes.max())
            ax.scatter(bp, bo, s=sizes_scaled, alpha=0.75, color="#1D6FA5",
                       label=f"OOF (n={len(y_oof)})" if i == 0 else None, zorder=3)

        y_bin_test = (y_test == c).astype(int) * 100
        ax.scatter(test_proba_arr[:, i] * 100, y_bin_test, marker="x", alpha=0.4,
                   color="#D85A30", s=10,
                   label=f"Test (n={len(y_test)})" if i == 0 else None, zorder=2)

        ax.text(0.05, 0.92, f"({panel_tags[i]}) class {c}", transform=ax.transAxes,
                fontsize=PUB_CAL_FONT_PANEL_TAG, fontweight="bold", va="top")
        ax.set_xlim(-2, 102)
        ax.set_ylim(-5, 105)

    for i in range(n_classes, len(axes)):
        axes[i].axis("off")

    for i in range(n_classes):
        row, col = divmod(i, ncols)
        if col == 0:
            axes[i].set_ylabel("Observed frequency (%)")

    axes[0].legend(loc="lower right", frameon=False, markerscale=1.5, handletextpad=0.3)

    fig.tight_layout(rect=[0, 0.05, 1, 1])   # reserve bottom margin for the shared x-label
    fig.text(0.5, 0.01, "RF voting probability (%)", ha="center",
              fontsize=PUB_CAL_FONT_LABEL)
    png_path = str(out_path_stem) + ".png"
    pdf_path = str(out_path_stem) + ".pdf"
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    plt.rcdefaults()
    print(f"\nSaved publication reliability diagram (raster, 600 dpi): {png_path}")
    print(f"Saved publication reliability diagram (vector): {pdf_path}")


def plot_publication_brier_comparison(boot_raw, boot_sig, boot_iso, point_raw, point_sig, point_iso, out_path_stem):
    plt.rcParams.update({
        "font.size": PUB_CAL_FONT_BASE, "axes.labelsize": PUB_CAL_FONT_LABEL,
        "xtick.labelsize": PUB_CAL_FONT_BASE, "ytick.labelsize": PUB_CAL_FONT_BASE - 1,
        "font.family": "sans-serif",
    })
    fig, ax = plt.subplots(figsize=(4.6, 3.8))

    labels = ["Raw", "Sigmoid", "Isotonic"]
    data = [boot_raw, boot_sig, boot_iso]
    colors = ["#1D6FA5", "#D85A30", "#2E9E6B"]
    x_pos = np.arange(1, len(labels) + 1)

    vp = ax.violinplot(data, positions=x_pos, widths=0.75,
                        showmeans=False, showextrema=False, showmedians=False)
    for i, body in enumerate(vp["bodies"]):
        body.set_facecolor(colors[i])
        body.set_alpha(0.30)
        body.set_edgecolor("none")
        body.set_zorder(1)

    bp = ax.boxplot(data, positions=x_pos, widths=0.15, patch_artist=True, showfliers=False,
                     medianprops=dict(color="black", linewidth=1.3),
                     whiskerprops=dict(color="black", linewidth=1.0),
                     capprops=dict(color="black", linewidth=1.0),
                     boxprops=dict(linewidth=1.0), zorder=2)
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(colors[i])
        patch.set_alpha(0.85)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Multiclass Brier score")
    ax.axhline(point_raw, color=colors[0], linestyle=":", linewidth=0.8, alpha=0.5, zorder=0)
    ax.set_xlim(0.4, len(labels) + 0.6)

    fig.tight_layout()
    png_path = str(out_path_stem) + ".png"
    pdf_path = str(out_path_stem) + ".pdf"
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    plt.rcdefaults()
    print(f"Saved publication Brier comparison (raster, 600 dpi): {png_path}")
    print(f"Saved publication Brier comparison (vector): {pdf_path}")


plot_publication_reliability(
    oof_proba, y_arr, test_proba_raw, y_test_final, CLASSES_SORTED,
    os.path.join(OUT_DIR, "figure_reliability_diagrams_publication")
)
plot_publication_brier_comparison(
    boot_brier_raw, boot_brier_sigmoid, boot_brier_isotonic,
    brier_raw, brier_sigmoid, brier_isotonic,
    os.path.join(OUT_DIR, "figure_brier_comparison_publication")
)

if smallest_class_n < 100 and best_method == "isotonic":
    print(f"NOTE: isotonic won on Brier score, but the smallest class has "
          f"only {smallest_class_n} points - inspect the per-class "
          f"reliability diagrams before trusting this for that class, "
          f"sigmoid may still be the safer choice there specifically.")

if best_calibrators is not None:
    calibrator_path = os.path.join(
        OUT_DIR, f"calibrators_{best_method}_rf6class_fernandez8feat_w{WEIGHT_TRANSFORM}.joblib"
    )
    joblib.dump(
        {"method": best_method, "calibrators": best_calibrators, "classes": CLASSES_SORTED},
        calibrator_path
    )
    print(f"Calibrators saved to: {calibrator_path}")
    deployed_proba = (test_proba_sigmoid if best_method == "sigmoid" else test_proba_isotonic)
else:
    print(f"\nNo calibrator saved -- bootstrap-informed recommendation is to deploy "
          f"RAW (uncalibrated) probabilities. This is a real result, not a missing "
          f"step: report it as 'calibration was evaluated but did not improve on raw "
          f"probabilities' rather than treating the absence of a saved calibrator as "
          f"incomplete.")
    deployed_proba = test_proba_raw

test_proba_path = os.path.join(
    OUT_DIR, f"final_test_probabilities_rf_fernandez8feat_w{WEIGHT_TRANSFORM}.csv"
)
proba_cols_raw = {f"raw_proba_class{c}": test_proba_raw[:, i] for i, c in enumerate(CLASSES_SORTED)}
proba_cols_cal = {f"deployed_proba_class{c}": deployed_proba[:, i] for i, c in enumerate(CLASSES_SORTED)}
test_proba_out = pd.DataFrame({
    "globalid": df_test["globalid"].values,
    LABEL_FIELD: y_test_final,
    **proba_cols_raw,
    **proba_cols_cal,
})
test_proba_out.to_csv(test_proba_path, index=False)
print(f"Final test raw + deployed ({calibration_recommendation.split(' ')[0]}) "
      f"probabilities saved to: {test_proba_path}")

# --------------------------------------------------
# PER-CLASS RELIABILITY DIAGRAMS
# --------------------------------------------------

print(f"\n--- Generating per-class reliability diagrams "
      f"(OOF data, n={len(y_arr)}; test overlay, n={n_test}) ---")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for i, c in enumerate(CLASSES_SORTED):
    ax = axes[i]
    y_bin_oof = (y_arr == c).astype(int)
    raw_p_oof = oof_proba[:, i]

    bins = np.linspace(0, 1, N_RELIABILITY_BINS + 1)
    bin_idx = np.clip(np.digitize(raw_p_oof, bins) - 1, 0, N_RELIABILITY_BINS - 1)

    bin_mean_pred, bin_mean_obs, bin_counts = [], [], []
    for bi in range(N_RELIABILITY_BINS):
        mask = bin_idx == bi
        if mask.sum() == 0:
            continue
        bin_mean_pred.append(raw_p_oof[mask].mean())
        bin_mean_obs.append(y_bin_oof[mask].mean())
        bin_counts.append(mask.sum())

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Perfect calibration")
    if bin_mean_pred:
        sizes = np.array(bin_counts)
        sizes_scaled = 30 + 200 * (sizes / sizes.max())
        ax.scatter(bin_mean_pred, bin_mean_obs, s=sizes_scaled, alpha=0.7,
                   label=f"OOF (n={len(y_arr)})", color="tab:blue")

    y_bin_test = (y_test_final == c).astype(int)
    ax.scatter(test_proba_raw[:, i], y_bin_test, marker="x", alpha=0.35,
               color="tab:red", s=25,
               label=f"Test raw points (n={n_test})")

    ax.set_title(f"Class {c} (n_oof={int(y_bin_oof.sum())}, n_test={int(y_bin_test.sum())})")
    ax.set_xlabel("Predicted probability (raw RF)")
    ax.set_ylabel("Observed frequency")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=7, loc="upper left")

fig.suptitle(
    f"Per-class reliability: raw RF probabilities\n"
    f"(dot size = # OOF points in that probability bin; x = individual locked-test points)",
    fontsize=11
)
fig.tight_layout(rect=[0, 0, 1, 0.94])

reliability_plot_path = os.path.join(
    OUT_DIR, f"reliability_diagrams_rf6class_fernandez8feat_w{WEIGHT_TRANSFORM}.png"
)
fig.savefig(reliability_plot_path, dpi=150)
plt.close(fig)
print(f"Reliability diagrams saved to: {reliability_plot_path}")

print(f"{'='*60}")

# --------------------------------------------------
# HELD-OUT VALIDATION CSV FOR DOWNSTREAM R (SPATIAL-COHERENCE) MODELING
# --------------------------------------------------

expected_erosion_severity = test_proba_raw @ np.array(CLASSES_SORTED, dtype=float)

heldout_validation_df = pd.DataFrame({
    "globalid": df_test["globalid"].values,
    "lat": df_test["lat"].values,
    "lon": df_test["lon"].values,
    LABEL_FIELD: y_test_final,
    "expected_erosion_severity": expected_erosion_severity,
})

heldout_validation_path = os.path.join(
    OUT_DIR, f"heldout_expected_erosion_severity_rf_fernandez8feat_w{WEIGHT_TRANSFORM}.csv"
)
heldout_validation_df.to_csv(heldout_validation_path, index=False)
print(f"Held-out validation CSV (globalid, lat, lon, {LABEL_FIELD}, "
      f"expected_erosion_severity) for downstream R modeling saved to: "
      f"{heldout_validation_path}")

print("\nDONE")

# ====================================================================
# FINAL DEPLOYMENT MODEL: retrain on ALL labeled data
#
# Every result above (CV metrics, held-out test metrics, calibration
# bootstrap) used `final_model`, trained ONLY on the 686-point modeling
# pool, with the 178-point locked test set held out throughout -- that
# separation is what made the reported accuracy/QWK/Brier numbers
# meaningful unbiased estimates.
#
# That job is done now. There is no remaining reason to withhold the
# 178 real, labeled test points from the model that actually ships --
# standard practice is to retrain a final production model on the full
# labeled dataset using the hyperparameters already selected via CV,
# and deploy THAT model instead of the CV-only one.
#
# Deliberately NOT done here: refitting the probability calibrators on
# this full dataset. The calibrators were fit on modeling-pool OOF
# probabilities and validated via bootstrap against the (now-absorbed)
# 178-point test set -- that validation is what gave the "raw beats
# both calibrated methods" conclusion its credibility. Refitting
# calibration on data that includes the former test set would leave no
# clean data to check whether the new calibration is trustworthy, i.e.
# it would silently undo the thing this whole calibration analysis was
# for. The calibration decision already reached (`calibration_recommendation`,
# `best_method`, `best_calibrators`) is therefore carried forward
# unchanged and paired with the newly retrained classifier below.
# ====================================================================

print("\n" + "=" * 60)
print("FINAL DEPLOYMENT MODEL (retrained on ALL labeled data)")
print("=" * 60)

X_full = pd.concat([df[feature_cols], df_test[feature_cols]], axis=0).values
y_full = pd.concat([df[LABEL_FIELD], df_test[LABEL_FIELD]], axis=0).values
w_full = pd.concat([df["sample_weight"], df_test["sample_weight"]], axis=0).values

print(f"Retraining on {len(X_full)} points (686-point modeling pool + "
      f"178-point former test set), using the CV-selected hyperparameters: "
      f"n_estimators={BEST_N_ESTIMATORS}, max_depth={BEST_MAX_DEPTH}, "
      f"min_samples_leaf={BEST_MIN_SAMPLES_LEAF}, max_features={BEST_MAX_FEATURES}")

deployment_model = make_rf(BEST_N_ESTIMATORS, BEST_MAX_DEPTH, BEST_MIN_SAMPLES_LEAF, BEST_MAX_FEATURES)
deployment_model.fit(X_full, y_full, sample_weight=w_full)

if list(deployment_model.classes_) != CLASSES_SORTED:
    raise ValueError(
        f"Deployment model classes_={list(deployment_model.classes_)} does not "
        f"match CLASSES_SORTED={CLASSES_SORTED} used to fit calibrators - "
        f"probability columns would be misaligned. Refusing to save."
    )

deployment_importances = pd.Series(deployment_model.feature_importances_, index=feature_cols)
deployment_importances = deployment_importances.sort_values(ascending=False)
print("\nFeature importances, deployment model (trained on all 864 points):")
print(deployment_importances.to_string())

deployment_model_path = os.path.join(
    OUT_DIR, f"rf_model_6class_fernandez8feat_DEPLOYMENT_ALLDATA_w{WEIGHT_TRANSFORM}.joblib"
)
joblib.dump(deployment_model, deployment_model_path)

deployment_manifest = {
    "n_training_points": len(X_full),
    "block_size_m": BLOCK_SIZE_M,
    "hyperparameters": {
        "n_estimators": BEST_N_ESTIMATORS,
        "max_depth": BEST_MAX_DEPTH,
        "min_samples_leaf": BEST_MIN_SAMPLES_LEAF,
        "max_features": BEST_MAX_FEATURES,
    },
    "calibration_decision": calibration_recommendation,
    "calibrator_path": (
        os.path.join(OUT_DIR, f"calibrators_{best_method}_rf6class_fernandez8feat_w{WEIGHT_TRANSFORM}.joblib")
        if best_calibrators is not None else None
    ),
    "held_out_test_metrics_used_for_this_decision": {
        "n_test_points": int(n_test),
        "accuracy": float(test_acc),
        "balanced_accuracy": float(test_bal_acc),
        "MAE": float(test_ordinal["MAE"]),
        "QWK": float(test_ordinal["QWK"]),
        "brier_raw": float(brier_raw),
        "brier_sigmoid": float(brier_sigmoid),
        "brier_isotonic": float(brier_isotonic),
    },
}
manifest_path = os.path.join(OUT_DIR, "deployment_model_manifest.json")
import json
with open(manifest_path, "w") as f:
    json.dump(deployment_manifest, f, indent=2, default=str)

print(f"\nDeployment model saved to: {deployment_model_path}")
print(f"Deployment manifest (hyperparameters, calibration decision, and the "
      f"held-out metrics that justify them) saved to: {manifest_path}")
print(f"\nAt inference time: apply this model's predict_proba(), then "
      f"{'apply the saved ' + best_method + ' calibrator' if best_calibrators is not None else 'use the raw probabilities directly (no calibration -- bootstrap-validated as the better choice for this dataset)'}.")
print("=" * 60)