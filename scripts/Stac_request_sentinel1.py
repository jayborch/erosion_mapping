"""
Stac_request_sentinel1.py — Sentinel-1 raw cube extraction (research-grade)

Brought in line with the Sentinel-2 extraction script's design:
  - Plot-type filter (reiturgerd == "s21") applied before any network work.
  - Season window matched to the Sentinel-2 script (Jul 15 - Aug 14). SAR
    backscatter isn't subject to the same NDVI-phenology-drift concern
    that motivated shortening the S2 window, but S1 and S2 features for
    the same point/year will eventually be fused - if the two sources
    pulled from different-length windows, "same point, same year" would
    silently mean two different observation periods. Matched here purely
    for that fusion-time consistency, not a SAR-specific reason.
  - Retry-with-backoff on ALL network calls (search + every band read),
    not just pystac's APIError - the original script's bare
    `except Exception: return []` treated a transient network failure
    identically to "no items exist", with no way to tell them apart later.
  - Per-point audit log (CSV, append-as-you-go): success / no_data /
    failed, matching the S2 script's terminal-status design.
  - Resumable: success/no_data are skipped on rerun; failed points are
    re-attempted, so a rerun heals gaps instead of leaving them silently
    unresolved.
  - TOP_K cap removed. Orbit-grouping already guarantees consistent
    viewing geometry within the selected group; capping the DEPTH of that
    group to 10 after removing the equivalent cap from the S2 script
    would be an inconsistency - keep every scene in the best-covered
    orbit group and let the downstream patches script weight by count,
    the same way S2 does with n_usable_scenes.
"""

import os
import csv
import time
import random
import socket
import datetime as dt
from collections import defaultdict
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
os.environ["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"] = ".tif,.tiff"  # RTC assets are .rtc.tiff, not .tif
os.environ["GDAL_HTTP_MERGE_CONSECUTIVE_RANGES"] = "YES"
os.environ["GDAL_CACHEMAX"] = "512"
os.environ["GDAL_HTTP_VERSION"] = "2"
os.environ["VSI_CACHE"] = "TRUE"
os.environ["CPL_VSIL_CURL_CACHE_SIZE"] = "200000000"

# -----------------------------
# SETTINGS
# -----------------------------
DATA_PATH = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\data\GroLind_punktar.shp"
OUT_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\s1_cubes"
LOG_PATH = os.path.join(OUT_DIR, "_run_log.csv")

os.makedirs(OUT_DIR, exist_ok=True)

# Only plots with reiturgerd == "s21" are valid GroLind erosion points;
# everything else in the shapefile must be excluded before any network work.
EXCLUSION_FIELD = "reiturgerd"
VALID_PLOT_TYPE = "s21"

# Matched to the Sentinel-2 script's window - see module docstring.
SEASON_START = "07-15"
SEASON_END = "08-14"

WIN_SIZE = 5
R = WIN_SIZE // 2
PIXEL_SIZE = 10.0  # meters - Sentinel-1 RTC native resolution on Planetary Computer

MAX_RETRIES = 5
BASE_DELAY = 2.0
BAND_READ_WORKERS = 2  # only VV/VH - modest benefit, kept consistent with S2 script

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


def extract_year(v):
    try:
        y = int(str(v)[:4])
        if 1990 <= y <= 2100:
            return y
    except Exception:
        pass
    return None


# -----------------------------
# GENERIC RETRY WRAPPER (matches S2 script)
# -----------------------------
def retry_call(fn, *args, label="", max_retries=MAX_RETRIES, **kwargs):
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
# LOAD + FILTER DATA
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
    "relative_orbit", "orbit_state", "search_attempts", "error", "timestamp",
]


def load_log():
    completed = {}
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                completed[(row["globalid"], str(row["year"]))] = row["status"]
    return completed


def append_log(row):
    write_header = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# -----------------------------
# STAC SEARCH
# -----------------------------
def _run_search(lon, lat, year):
    bbox = [lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01]
    search = client.search(
        collections=["sentinel-1-rtc"],
        bbox=bbox,
        datetime=f"{year}-{SEASON_START}T00:00:00Z/{year}-{SEASON_END}T23:59:59Z",
        max_items=100,
    )
    return list(search.items())


def get_s1_items(lon, lat, year):
    """
    Returns (items, attempts, status). status is 'ok' (items may be an
    empty list - a genuine, terminal "no data" result) or 'failed'
    (retries exhausted on a transient error - should be re-attempted).
    """
    try:
        items, attempts = retry_call(
            _run_search, lon, lat, year, label=f"search({lon:.4f},{lat:.4f},{year})"
        )
        return items, attempts, "ok"
    except RETRYABLE_EXCEPTIONS as e:
        return [], MAX_RETRIES, f"failed: {e!r}"


# -----------------------------
# ORBIT SELECTION (unchanged - correct, SAR-specific design)
# Sentinel-1 revisits a given location via a small, fixed set of relative
# orbits (mixing ascending/descending). Which ones cover a given point is
# not known in advance and varies spatially across Iceland, so it has to
# be determined empirically per point: group the returned items by
# sat:relative_orbit, and keep whichever group has the most scenes. This
# maximizes temporal depth while guaranteeing consistent viewing geometry
# (incidence angle, look direction) within the resulting composite - mixing
# orbits would confound backscatter differences from terrain geometry
# (layover/shadow/foreshortening) with real ground-surface signal.
#
# NOTE: no TOP_K truncation after selecting the group - see module
# docstring. Every scene in the best-covered orbit group is kept.
# -----------------------------
def select_best_orbit_group(items):
    groups = defaultdict(list)
    for item in items:
        rel_orbit = item.properties.get("sat:relative_orbit")
        if rel_orbit is None:
            continue
        groups[rel_orbit].append(item)

    if not groups:
        return []

    def group_key(kv):
        rel_orbit, group_items = kv
        n = len(group_items)
        orbit_state = group_items[0].properties.get("sat:orbit_state", "")
        ascending_pref = 1 if orbit_state == "ascending" else 0
        return (n, ascending_pref, -rel_orbit)

    _, best_items = max(groups.items(), key=group_key)
    return sorted(best_items, key=lambda x: x.properties.get("datetime", ""))


# -----------------------------
# READ ONE BAND, WARPED ONTO THE POINT'S REFERENCE GRID
# -----------------------------
def _read_band(href, ref_crs, ref_transform, resampling=Resampling.bilinear):
    with rasterio.open(href) as src:
        with WarpedVRT(
            src,
            crs=ref_crs,
            transform=ref_transform,
            width=WIN_SIZE,
            height=WIN_SIZE,
            resampling=resampling,
            src_nodata=src.nodata,
            nodata=np.nan,
        ) as vrt:
            return vrt.read(1, out_dtype="float32")


def read_band_on_ref_grid(href, ref_crs, ref_transform, label=""):
    result, _ = retry_call(_read_band, href, ref_crs, ref_transform, label=f"band_read({label})")
    return result


# -----------------------------
# PROCESS POINT
# -----------------------------
def process_point(globalid, lon, lat, year):
    all_items, search_attempts, search_status = get_s1_items(lon, lat, year)

    if search_status != "ok":
        return dict(status="failed", n_scenes=0, n_scenes_failed=0,
                     relative_orbit="", orbit_state="",
                     search_attempts=search_attempts, error=search_status)

    items = select_best_orbit_group(all_items)
    if not items:
        return dict(status="no_data", n_scenes=0, n_scenes_failed=0,
                     relative_orbit="", orbit_state="",
                     search_attempts=search_attempts, error="")

    rel_orbit_used = items[0].properties.get("sat:relative_orbit")
    orbit_state_used = items[0].properties.get("sat:orbit_state")

    ref_crs = None
    ref_transform = None
    cube = []
    n_scenes_failed = 0
    last_error = ""

    for item in items:
        try:
            signed = pc.sign(item)
            assets = signed.assets

            if "vv" not in assets or "vh" not in assets:
                n_scenes_failed += 1
                last_error = "missing_asset"
                continue

            if ref_crs is None:
                with rasterio.open(assets["vv"].href) as vv_probe:
                    if not vv_probe.crs:
                        n_scenes_failed += 1
                        last_error = "no_crs"
                        continue
                    ref_crs = vv_probe.crs

                transformer = Transformer.from_crs("EPSG:4326", ref_crs, always_xy=True)
                x, y = transformer.transform(lon, lat)
                left = x - R * PIXEL_SIZE
                top = y + R * PIXEL_SIZE
                ref_transform = from_origin(left, top, PIXEL_SIZE, PIXEL_SIZE)

            def _read_one(pol):
                arr = read_band_on_ref_grid(
                    assets[pol].href, ref_crs, ref_transform, label=f"{globalid}_{year}_{pol}"
                )
                return pol, arr

            band_arrays = {}
            band_read_error = None
            with ThreadPoolExecutor(max_workers=BAND_READ_WORKERS) as pool:
                futures = {pool.submit(_read_one, pol): pol for pol in ("vv", "vh")}
                for fut in as_completed(futures):
                    try:
                        pol, arr = fut.result()
                        band_arrays[pol] = arr
                    except RETRYABLE_EXCEPTIONS as e:
                        band_read_error = e

            if band_read_error is not None or len(band_arrays) != 2:
                n_scenes_failed += 1
                last_error = repr(band_read_error) if band_read_error else "incomplete_bands"
                print(f"[scene failed] {globalid}, {year}, {item.id}: {last_error}")
                continue

            vv, vh = band_arrays["vv"], band_arrays["vh"]
            assert vv.shape == (WIN_SIZE, WIN_SIZE), f"Unexpected VV shape {vv.shape}"
            assert vh.shape == (WIN_SIZE, WIN_SIZE), f"Unexpected VH shape {vh.shape}"

            cube.append(np.stack([vv, vh], axis=0))

        except RETRYABLE_EXCEPTIONS as e:
            n_scenes_failed += 1
            last_error = repr(e)
            print(f"[scene failed] {globalid}, {year}, {item.id}: {e!r}")
            continue

    if len(cube) == 0:
        return dict(status="failed", n_scenes=0, n_scenes_failed=n_scenes_failed,
                     relative_orbit=rel_orbit_used or "", orbit_state=orbit_state_used or "",
                     search_attempts=search_attempts, error=last_error or "all_scenes_failed")

    cube = np.stack(cube, axis=0)  # (time, 2, 5, 5)
    bounds = array_bounds(WIN_SIZE, WIN_SIZE, ref_transform)

    out_path = os.path.join(OUT_DIR, f"{globalid}_{year}.npz")
    np.savez_compressed(
        out_path,
        cube=cube,
        globalid=globalid,
        year=year,
        n_scenes=cube.shape[0],
        n_scenes_failed=n_scenes_failed,
        relative_orbit=rel_orbit_used,
        orbit_state=orbit_state_used,
        crs=ref_crs.to_wkt(),
        transform=np.array(ref_transform)[:6],
        bounds=np.array(bounds),
    )

    return dict(status="success", n_scenes=cube.shape[0], n_scenes_failed=n_scenes_failed,
                 relative_orbit=rel_orbit_used or "", orbit_state=orbit_state_used or "",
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
                "n_scenes": 0, "n_scenes_failed": 0, "relative_orbit": "",
                "orbit_state": "", "search_attempts": 0, "error": "no_valid_year",
                "timestamp": dt.datetime.utcnow().isoformat(),
            })
            continue

        key = (str(globalid), str(year))
        if completed.get(key) in terminal_statuses:
            continue

        lon, lat = row.geometry.x, row.geometry.y

        result = process_point(globalid, lon, lat, year)
        result["globalid"] = globalid
        result["year"] = year
        result["timestamp"] = dt.datetime.utcnow().isoformat()
        append_log(result)
        completed[key] = result["status"]

    print("DONE - RAW SENTINEL-1 CUBES EXTRACTED (see _run_log.csv for full audit trail)")

    statuses = {}
    for status in completed.values():
        statuses[status] = statuses.get(status, 0) + 1
    print("Status summary:", statuses)
    if statuses.get("failed", 0) > 0:
        print(f"NOTE: {statuses['failed']} points are still marked 'failed' - "
              f"rerun this script to retry them (already-resolved points are skipped).")


if __name__ == "__main__":
    main()