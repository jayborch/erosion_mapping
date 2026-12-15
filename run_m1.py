"""
run_m1.py — one command to run M1.

ANNUAL MAP (normal yearly use) - stages 09-13 for one summer, using the
frozen model in models/<MODEL_VERSION>/:

    py run_m1.py --year 2026

RETRAIN (deliberate, only when there are new field labels or a method
change) - stages 00a-08. The new model is written to outputs/model/ and is
NOT used for maps until it is promoted to a new models/M1-vX.Y/ folder:

    py run_m1.py --retrain

Options:
    --from 11      start at a given stage (e.g. after fixing a failure)
    --dry-run      print what would run, without running anything

Behaviour:
  - Stages run in order, and the run stops at the first stage that fails.
  - Before an annual run, the frozen model's SHA-256 fingerprint is checked
    against its manifest. If the file has changed, nothing runs.
  - Each annual run writes run_info.json into outputs/predictions/<YEAR>/,
    appending one record per attempt: the year, model version and fingerprint, git commit and tag,
    package versions, which stages ran, timings and the outcome.
  - Stage 09 is resumable: rerunning the same year picks up where it
    stopped instead of re-downloading finished tiles.
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.join(REPO_ROOT, "pipeline")

ANNUAL_STAGES = [
    "09_build_inference_tiles_pc.py",
    "10_predict_tiles.py",
    "11_build_final_maps.py",
    "12_build_exclusion_mask.py",
    "13_apply_exclusion_mask.py",
]

RETRAIN_STAGES = [
    "00a_fetch_iceland_boundary.py",
    "00b_dem_derivatives.R",
    "01_stac_request_sentinel2.py",
    "02_stac_request_sentinel1.py",
    "03_sentinel2_to_patches.py",
    "04_sentinel1_to_patches.py",
    "05_dem_to_patches.py",
    "06_fuse_patches.py",
    "07_build_training_table.py",
    "08_train_rf_model.py",
]


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info():
    def _git(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except Exception:
            return None
    return {
        "commit": _git("rev-parse", "HEAD"),
        "describe": _git("describe", "--tags", "--always", "--dirty"),
        "uncommitted_changes": bool(_git("status", "--porcelain")),
    }


def package_versions():
    versions = {"python": platform.python_version()}
    for name in ["sklearn", "joblib", "numpy", "rasterio", "geopandas", "pystac_client"]:
        try:
            versions[name] = __import__(name).__version__
        except Exception:
            versions[name] = None
    return versions


def verify_frozen_model(config):
    with open(config.MODEL_MANIFEST) as f:
        manifest = json.load(f)
    if not os.path.exists(config.DEPLOYMENT_MODEL):
        sys.exit(f"Frozen model not found: {config.DEPLOYMENT_MODEL}")
    actual = sha256_of(config.DEPLOYMENT_MODEL)
    if actual != manifest["sha256"]:
        sys.exit(
            f"Frozen model fingerprint MISMATCH for {config.MODEL_VERSION}:\n"
            f"  expected {manifest['sha256']}\n  found    {actual}\n"
            f"The model file has changed. Restore it from git "
            f"(git checkout -- models/) - nothing was run."
        )
    trained = manifest.get("trained_with", {})
    try:
        import sklearn
        if trained.get("scikit-learn") and sklearn.__version__ != trained["scikit-learn"]:
            print(f"WARNING: scikit-learn {sklearn.__version__} installed, model was "
                  f"trained with {trained['scikit-learn']}. Install the pinned versions "
                  f"from requirements.txt to be safe.")
    except ImportError:
        pass
    print(f"Model {config.MODEL_VERSION} verified (sha256 {actual[:12]}...)")
    return manifest, actual


def run_stage(script, env):
    path = os.path.join(PIPELINE_DIR, script)
    cmd = ["Rscript", path] if script.endswith(".R") else [sys.executable, path]
    print(f"\n{'=' * 70}\n{script}   [{now()}]\n{'=' * 70}", flush=True)
    t0 = time.time()
    result = subprocess.run(cmd, cwd=REPO_ROOT, env=env)
    return result.returncode, round(time.time() - t0)


def main():
    parser = argparse.ArgumentParser(description="Run the M1 erosion pipeline.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--year", type=int, help="make the annual map for this summer (stages 09-13)")
    mode.add_argument("--retrain", action="store_true", help="rebuild training data and retrain (stages 00a-08)")
    parser.add_argument("--from", dest="start", help="start at this stage number, e.g. 11")
    parser.add_argument("--dry-run", action="store_true", help="list the stages without running them")
    args = parser.parse_args()

    env = os.environ.copy()
    if args.year:
        env["EROSION_YEAR"] = str(args.year)
        os.environ["EROSION_YEAR"] = str(args.year)  # so config below resolves this year's paths

    sys.path.insert(0, PIPELINE_DIR)
    import config

    stages = ANNUAL_STAGES if args.year else RETRAIN_STAGES
    if args.start:
        prefix = args.start.zfill(2)
        idx = [i for i, s in enumerate(stages) if s.startswith(prefix)]
        if not idx:
            sys.exit(f"No stage starting with '{prefix}' in this mode: {stages}")
        stages = stages[idx[0]:]

    label = f"annual map {args.year}" if args.year else "RETRAIN"
    print(f"M1 run: {label}\nProject root: {config.PROJECT_ROOT}\nStages: {', '.join(stages)}")
    if args.dry_run:
        return

    run_info = {
        "mode": "annual" if args.year else "retrain",
        "year": args.year,
        "started": now(),
        "git": git_info(),
        "packages": package_versions(),
        "stages": [],
        "status": "running",
    }
    if run_info["git"]["uncommitted_changes"]:
        print("NOTE: the repo has uncommitted changes - this run won't match any tagged version exactly.")

    info_path = None
    if args.year:
        manifest, sha = verify_frozen_model(config)
        run_info["model"] = {"version": config.MODEL_VERSION, "file": manifest["model_file"], "sha256": sha}
        os.makedirs(config.PREDICTIONS_DIR, exist_ok=True)
        info_path = os.path.join(config.PREDICTIONS_DIR, "run_info.json")

    # run_info.json keeps a list of every attempt for this year (a failed
    # run followed by a --from resume shows up as two entries).
    history = []
    if info_path and os.path.exists(info_path):
        try:
            with open(info_path) as f:
                history = json.load(f).get("runs", [])
        except (json.JSONDecodeError, AttributeError):
            history = []

    def save():
        if info_path:
            with open(info_path, "w") as f:
                json.dump({"runs": history + [run_info]}, f, indent=2)

    save()
    for script in stages:
        code, secs = run_stage(script, env)
        run_info["stages"].append({"stage": script, "exit_code": code, "seconds": secs})
        if code != 0:
            run_info["status"] = f"failed at {script}"
            run_info["finished"] = now()
            save()
            num = script.split("_")[0]
            again = f"--year {args.year}" if args.year else "--retrain"
            sys.exit(f"\nSTOPPED: {script} failed (exit code {code}). Fix it, then resume with:\n"
                     f"  py run_m1.py {again} --from {num}")
        save()

    run_info["status"] = "success"
    run_info["finished"] = now()
    save()

    if args.year:
        print(f"\nDONE: {args.year} maps in {config.FINAL_MAPS_DIR}\nRun record: {info_path}")
    else:
        print(f"\nDONE: new model in {config.MODEL_DIR}. It is NOT used for maps yet.\n"
              f"To deploy it, copy it plus a new manifest into models/M1-vX.Y/, "
              f"set MODEL_VERSION in pipeline/config.py, commit, and tag M1-vX.Y.")


if __name__ == "__main__":
    main()
