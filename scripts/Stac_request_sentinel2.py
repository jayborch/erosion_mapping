"""
Stac_request_sentinel2.py — Sentinel-2 raw cube extraction (research-grade)

Changes from the original version:
  - 11 bands per scene: 4x native 10m + 6x 20m (resampled to 10m, bilinear)
    + SCL (resampled to 10m, nearest). 60m bands (B01, B09) intentionally
    excluded.
  - No tile-level eo:cloud_cover pre-filter, no top-K cap. All scenes in
    the season window are pulled; per-pixel SCL-based quality scoring
    downstream (sentinel2_to_patches.py) is the real filter.
  - Dedup of scenes that represent the same physical acquisition split
    across adjacent MGRS tiles (same s2:datatake_id) to avoid inflating
    the temporal "depth" of a point with duplicate looks.
  - Retry-with-backoff on ALL network calls (search + every band read),
    not just pystac's APIError, since transient connection/timeout
    errors were previously unhandled and could kill the whole run.
  - Per-point audit log (CSV, append-as-you-go) distinguishing:
        success   - cube written, N scenes
        no_data   - search succeeded, genuinely zero items in window
        failed    - retries exhausted on something transient; NOT a
                    terminal result, will be re-attempted on rerun
  - Resumable: on restart, points already logged as success/no_data are
    skipped; points logged as failed (or entirely un-logged, e.g. after
    a hard crash) are re-attempted. This is what "heals" a run instead
    of silently leaving permanent gaps.
"""

import os
import csv
import time
import random
import socket
import datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import geopandas as gpd
import rasterio
import rasterio.errors
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin, array_bounds
from pyproj import Transformer
from pystac_client import Client
from pystac_client.exceptions import APIError
import planetary_computer as pc
from tqdm import tqdm
import requests

# -----------------------------
# GDAL / network tuning for repeated remote COG reads
# -----------------------------
os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
os.environ["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"] = ".tif"
os.environ["GDAL_HTTP_MERGE_CONSECUTIVE_RANGES"] = "YES"
os.environ["GDAL_CACHEMAX"] = "512"
os.environ["GDAL_HTTP_VERSION"] = "2"
os.environ["VSI_CACHE"] = "TRUE"
os.environ["CPL_VSIL_CURL_CACHE_SIZE"] = "200000000"


# -----------------------------
# SETTINGS
# -----------------------------
DATA_PATH = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\data\GroLind_punktar.shp"
OUT_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\cubes_raw"
LOG_PATH = os.path.join(OUT_DIR, "_run_log.csv")

os.makedirs(OUT_DIR, exist_ok=True)

SEASON_START = "07-15"
SEASON_END = "08-14"

# Only plots with reiturgerd == "s21" are valid GroLind erosion points;
# everything else in the shapefile is a different plot type and must be
# excluded before any network work happens.
EXCLUSION_FIELD = "reiturgerd"
VALID_PLOT_TYPE = "s21"

# Safety valve. Smoke-test data showed 40 was binding on ~46% of points
# (truncating real available coverage, not just guarding against a
# runaway search), so this is set well above the observed ceiling.
MAX_ITEMS_SAFETY = 100

# Sentinel-2 L2A Processing Baseline 04.00 (operational 2022-01-25 onward)
# introduced a per-band BOA_ADD_OFFSET (currently -1000) so dark-surface
# reflectance isn't clipped at encoding time. Planetary Computer does NOT
# apply this correction automatically. Scenes must be harmonized to a
# single consistent convention or cross-year comparisons (and the
# temporal composite itself, for points whose time series straddles the
# baseline change) will be systematically biased.
BASELINE_OFFSET_CUTOFF = "04.00"
BOA_ADD_OFFSET = -1000

# Band reads within one scene are independent I/O — read them concurrently.
BAND_READ_WORKERS = 6

WIN_SIZE = 5
R = WIN_SIZE // 2
PIXEL_SIZE = 10.0  # meters - target grid resolution for all bands

# 10m native + 20m (resampled to 10m). 60m bands (B01, B09) excluded.
BAND_ASSETS_10M = ["B02", "B03", "B04", "B08"]
BAND_ASSETS_20M = ["B05", "B06", "B07", "B8A", "B11", "B12"]
SCL_ASSET = "SCL"
BAND_ASSETS = BAND_ASSETS_10M + BAND_ASSETS_20M + [SCL_ASSET]  # 11 total

MAX_RETRIES = 5
BASE_DELAY = 2.0  # seconds, exponential backoff base

RETRYABLE_EXCEPTIONS = (
    APIError,
    requests.exceptions.RequestException,
    rasterio.errors.RasterioIOError,
    socket.timeout,
    ConnectionError,
    TimeoutError,
    OSError,
)

client = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")


def needs_baseline_harmonization(item):
    """
    True if this scene's DNs must be shifted back to the pre-04.00
    convention (i.e. subtract the BOA_ADD_OFFSET and clip at 0).
    Prefers the authoritative s2:processing_baseline property; falls
    back to acquisition date if that property is ever absent.
    """
    baseline = item.properties.get("s2:processing_baseline")
    if baseline is not None:
        try:
            return float(baseline) >= float(BASELINE_OFFSET_CUTOFF)
        except ValueError:
            pass
    cutoff_date = dt.date(2022, 1, 25)
    item_date = item.datetime.date() if item.datetime else None
    return item_date is not None and item_date >= cutoff_date


def extract_year(value):
    try:
        y = int(str(value)[:4])
        if y < 1990 or y > 2100:
            return None
        return y
    except Exception:
        return None


# -----------------------------
# GENERIC RETRY WRAPPER
# -----------------------------
def retry_call(fn, *args, label="", max_retries=MAX_RETRIES, **kwargs):
    """
    Calls fn(*args, **kwargs), retrying on RETRYABLE_EXCEPTIONS with
    exponential backoff + jitter. Returns (result, attempts_used).
    Raises the last exception if all retries are exhausted.
    """
    last_exc = None
    for attempt in range(max_retries):
        try:
            result = fn(*args, **kwargs)
            return result, attempt + 1
        except RETRYABLE_EXCEPTIONS as e:
            last_exc = e
            delay = BASE_DELAY * (2 ** attempt) + random.uniform(0, 1.0)
            print(f"[retry] {label} attempt {attempt + 1}/{max_retries} "
                  f"failed: {e!r}. Sleeping {delay:.1f}s")
            time.sleep(delay)
    raise last_exc


# -----------------------------
# LOAD DATA
# -----------------------------
gdf = gpd.read_file(DATA_PATH)

if EXCLUSION_FIELD not in gdf.columns:
    raise ValueError(
        f"Shapefile has no '{EXCLUSION_FIELD}' column - cannot apply the "
        f"exclusion filter. Available columns: {list(gdf.columns)}"
    )

n_before = len(gdf)
gdf = gdf[gdf[EXCLUSION_FIELD] == VALID_PLOT_TYPE].copy()
print(f"Shapefile rows after keeping only {EXCLUSION_FIELD} == "
      f"'{VALID_PLOT_TYPE}': {len(gdf)} (dropped {n_before - len(gdf)} "
      f"excluded/invalid sites)")

if gdf.crs is None:
    gdf = gdf.set_crs("EPSG:3057")

gdf_ll = gdf.to_crs("EPSG:4326")


# -----------------------------
# AUDIT LOG
# -----------------------------
LOG_FIELDS = [
    "globalid", "year", "status", "n_scenes", "n_scenes_failed",
    "search_attempts", "error", "timestamp",
]


def load_log():
    """Returns dict {(globalid, year): status} from any existing log."""
    completed = {}
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (row["globalid"], str(row["year"]))
                completed[key] = row["status"]
    return completed


def append_log(row):
    write_header = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# -----------------------------
# STAC QUERY (no cloud filter, no top-K cap, deduped)
# -----------------------------
def _run_search(lon, lat, year):
    bbox = [lon - 0.005, lat - 0.005, lon + 0.005, lat + 0.005]
    search = client.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{year}-{SEASON_START}T00:00:00Z/{year}-{SEASON_END}T23:59:59Z",
        max_items=MAX_ITEMS_SAFETY,
    )
    return list(search.items())


def get_items(lon, lat, year):
    """
    Returns (items, attempts, status) where status is one of:
      'ok'      - search succeeded (items may still be an empty list)
      'failed'  - retries exhausted on a transient error
    Deduplicates scenes sharing the same s2:datatake_id (adjacent-tile
    overlap of the same physical acquisition), keeping the first.
    """
    try:
        items, attempts = retry_call(
            _run_search, lon, lat, year, label=f"search({lon:.4f},{lat:.4f},{year})"
        )
    except RETRYABLE_EXCEPTIONS as e:
        return [], MAX_RETRIES, f"failed: {e!r}"

    if not items:
        return [], attempts, "ok"

    items = sorted(items, key=lambda x: x.datetime)

    seen_datatakes = set()
    deduped = []
    for item in items:
        dt_id = item.properties.get("s2:datatake_id")
        if dt_id is not None and dt_id in seen_datatakes:
            continue
        if dt_id is not None:
            seen_datatakes.add(dt_id)
        deduped.append(item)

    return deduped, attempts, "ok"


# -----------------------------
# READ ONE BAND, WARPED ONTO THE POINT'S REFERENCE GRID
# -----------------------------
def _read_band(href, ref_crs, ref_transform, resampling, dst_nodata):
    with rasterio.open(href) as src:
        with WarpedVRT(
            src,
            crs=ref_crs,
            transform=ref_transform,
            width=WIN_SIZE,
            height=WIN_SIZE,
            resampling=resampling,
            src_nodata=src.nodata,
            nodata=dst_nodata,
        ) as vrt:
            return vrt.read(1, out_dtype="float32")


def read_band_on_ref_grid(href, ref_crs, ref_transform, resampling, dst_nodata, label=""):
    result, _ = retry_call(
        _read_band, href, ref_crs, ref_transform, resampling, dst_nodata,
        label=f"band_read({label})",
    )
    return result


# -----------------------------
# PROCESS POINT
# -----------------------------
def process_point(globalid, lon, lat, year):
    """
    Returns a dict matching LOG_FIELDS (minus timestamp, added by caller).
    """
    items, search_attempts, search_status = get_items(lon, lat, year)

    if search_status != "ok":
        return dict(status="failed", n_scenes=0, n_scenes_failed=0,
                     search_attempts=search_attempts, error=search_status)

    if not items:
        return dict(status="no_data", n_scenes=0, n_scenes_failed=0,
                     search_attempts=search_attempts, error="")

    ref_crs = None
    ref_transform = None
    cube = []
    harmonized_flags = []
    n_scenes_failed = 0
    last_error = ""

    for item in items:
        try:
            signed = pc.sign(item)
            assets = signed.assets

            if not set(BAND_ASSETS).issubset(assets):
                n_scenes_failed += 1
                last_error = "missing_asset"
                continue

            if ref_crs is None:
                with rasterio.open(assets["B04"].href) as b4_probe:
                    ref_crs = b4_probe.crs

                transformer = Transformer.from_crs("EPSG:4326", ref_crs, always_xy=True)
                x, y = transformer.transform(lon, lat)

                left = x - R * PIXEL_SIZE
                top = y + R * PIXEL_SIZE
                ref_transform = from_origin(left, top, PIXEL_SIZE, PIXEL_SIZE)

            harmonize_this_scene = needs_baseline_harmonization(item)

            def _read_one(band):
                if band == SCL_ASSET:
                    resampling, dst_nodata = Resampling.nearest, 0
                else:
                    resampling, dst_nodata = Resampling.bilinear, np.nan
                arr = read_band_on_ref_grid(
                    assets[band].href, ref_crs, ref_transform,
                    resampling, dst_nodata, label=f"{globalid}_{year}_{band}",
                )
                # SCL is categorical class codes, never harmonized.
                if band != SCL_ASSET and harmonize_this_scene:
                    arr = arr + BOA_ADD_OFFSET
                    arr = np.clip(arr, 0, None)  # NaNs pass through unchanged
                return band, arr

            band_arrays = {}
            band_read_error = None
            with ThreadPoolExecutor(max_workers=BAND_READ_WORKERS) as pool:
                futures = {pool.submit(_read_one, band): band for band in BAND_ASSETS}
                for fut in as_completed(futures):
                    try:
                        band, arr = fut.result()
                        band_arrays[band] = arr
                    except RETRYABLE_EXCEPTIONS as e:
                        # Record but keep draining other futures so we don't
                        # leave orphaned threads; the whole scene is dropped
                        # below since it's incomplete either way.
                        band_read_error = e

            if band_read_error is not None or len(band_arrays) != len(BAND_ASSETS):
                n_scenes_failed += 1
                last_error = repr(band_read_error) if band_read_error else "incomplete_bands"
                print(f"[scene failed] {globalid}, {year}, {item.id}: {last_error}")
                continue

            patch = np.stack([band_arrays[b] for b in BAND_ASSETS], axis=0).astype(np.float32)
            cube.append(patch)
            harmonized_flags.append(harmonize_this_scene)

        except RETRYABLE_EXCEPTIONS as e:
            n_scenes_failed += 1
            last_error = repr(e)
            print(f"[scene failed] {globalid}, {year}, {item.id}: {e!r}")
            continue

    if len(cube) == 0:
        return dict(status="failed", n_scenes=0, n_scenes_failed=n_scenes_failed,
                     search_attempts=search_attempts,
                     error=last_error or "all_scenes_failed")

    cube = np.stack(cube, axis=0)  # (time, 11, 5, 5)
    bounds = array_bounds(WIN_SIZE, WIN_SIZE, ref_transform)

    out_path = os.path.join(OUT_DIR, f"{globalid}_{year}.npz")
    np.savez_compressed(
        out_path,
        cube=cube,
        band_order=np.array(BAND_ASSETS),
        globalid=globalid,
        year=year,
        n_scenes=cube.shape[0],
        n_scenes_failed=n_scenes_failed,
        harmonized_flags=np.array(harmonized_flags, dtype=bool),
        crs=ref_crs.to_wkt(),
        transform=np.array(ref_transform)[:6],
        bounds=np.array(bounds),
    )

    return dict(status="success", n_scenes=cube.shape[0], n_scenes_failed=n_scenes_failed,
                 search_attempts=search_attempts, error="")


# -----------------------------
# RUN
# -----------------------------
def main():
    completed = load_log()
    print(f"Loaded log: {len(completed)} previously-attempted (point, year) entries.")

    terminal_statuses = {"success", "no_data"}

    for i, row in tqdm(gdf_ll.iterrows(), total=len(gdf_ll)):
        globalid = gdf.loc[i, "globalid"] if "globalid" in gdf.columns else str(i)
        year = extract_year(row["ar_upphaf"])

        if year is None:
            append_log({
                "globalid": globalid, "year": "", "status": "no_data",
                "n_scenes": 0, "n_scenes_failed": 0, "search_attempts": 0,
                "error": "no_valid_year",
                "timestamp": dt.datetime.utcnow().isoformat(),
            })
            continue

        key = (str(globalid), str(year))
        if completed.get(key) in terminal_statuses:
            continue  # already resolved in a prior run — skip

        lon, lat = row.geometry.x, row.geometry.y

        result = process_point(globalid, lon, lat, year)
        result["globalid"] = globalid
        result["year"] = year
        result["timestamp"] = dt.datetime.utcnow().isoformat()
        append_log(result)
        completed[key] = result["status"]

    print("DONE - RAW CUBES EXTRACTED (see _run_log.csv for full audit trail)")

    # Quick reconciliation summary
    statuses = {}
    for status in completed.values():
        statuses[status] = statuses.get(status, 0) + 1
    print("Status summary:", statuses)
    if statuses.get("failed", 0) > 0:
        print(f"NOTE: {statuses['failed']} points are still marked 'failed' — "
              f"rerun this script to retry them (already-resolved points are skipped).")


if __name__ == "__main__":
    main()