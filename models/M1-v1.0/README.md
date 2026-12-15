# M1-v1.0 frozen model

This folder holds the deployed M1 model. Every annual map made with M1-v1.x loads exactly this file, so maps from different years are directly comparable.

- `rf_model_6class_fernandez8feat_DEPLOYMENT_ALLDATA_wnone.joblib`: the random forest, retrained on all 864 labelled points. It uses 500 trees, max depth 10, min_samples_leaf 10 and max_features 1.0. Raw, uncalibrated probabilities are used.
- `manifest.json`: the file's SHA-256 fingerprint, feature order, package versions, hyperparameters and held-out test metrics.

Rules:
- **Don't edit or overwrite these files.** `run_m1.py` checks the fingerprint before each run and refuses to continue if the file has changed.
- **Load it with the versions in the manifest** (scikit-learn 1.9.0). `.joblib` files are pickles and may not load, or may load with warnings, under other versions.
- **A retrained model becomes a new folder** (e.g. `models/M1-v2.0/`) plus a new git tag. It never replaces this one.
