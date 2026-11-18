"""
build_pc_inference_tiles.py — wall-to-wall Iceland feature tiles via
Microsoft Planetary Computer STAC (local alternative to
build_gee_inference_tiles.py, for use while the GEE project is in
noncommercial-tier restricted mode).

Reuses the proven logic from Stac_request_sentinel2.py (harmonization,
SCL masking, WarpedVRT resampling, retry/backoff) but restructured
around output TILES covering the whole country rather than small patches
around ground-truth points.

*** WHY TILES ARE MUCH SMALLER HERE THAN IN THE GEE VERSION ***
GEE's 100km tiles work because compositing happens server-side - only
the small aggregated result ever needs to exist as data you touch. Here,
every contributing scene's raw pixel data has to actually sit in local
RAM at some point before it can be composited. A 100km tile at 10m is
10000x10000 pixels; even ONE band, ONE scene, at float32, is 400MB - with
dozens of scenes across 5 bands, that's tens of GB per tile, which will
crash most machines. TILE_SIZE_M is reduced to 20km (25x more tiles than
the GEE version, but each is tractable), AND compositing is done ONE
BAND AT A TIME (read that band across all scenes for the tile, mask,
median, discard, move to the next band) rather than holding a full
multi-band multi-scene cube in memory at once.

*** BAND SELECTION - only what the deployed model actually needs ***
The training extraction script (Stac_request_sentinel2.py) pulled 11
bands to support the feature-set ablation experiments. The DEPLOYED
model only uses 5: B02, B03, B04, B08, B8A (+ NDVI, computed from B04/
B08). Fetching only those 5 (+ SCL for masking) cuts local download
volume by more than half versus reusing the full 11-band list.

*** SEASON WINDOW / NO FALLBACK / SCL CLASSES - matches the current GEE
inference script's design, not the point-extraction pipeline's ***
72-day window (2025-07-15 to 2025-09-25), single year, no multi-year
fallback (dropped as the biggest cost driver - same reasoning as GEE
script). SCL_CLEAR_CLASSES = [2,4,5,6,7] - water (6) included
deliberately, same precondition as the GEE script: a separate water-body
layer is expected to exclude water pixels from the final output; the
model was trained on land-only points and water predictions here are
out-of-distribution.

*** OUTPUT RESOLUTION - 50m, matching training patches exactly ***
Same reasoning as the GEE script: composite at native 10m, compute NDVI
at 10m from the composite, THEN aggregate to non-overlapping 50m patch
cells via block-averaging (numpy reshape + nanmean over 5x5 blocks) -
matches the true, non-overlapping 50m patch mean used in training,
not a smoothed continuous surface.
"""

import os
import csv
import time
import random
import socket
import datetime as dt
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import rasterio
import rasterio.errors
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin, array_bounds
from rasterio.warp import transform_bounds
from pyproj import Transformer
from pystac_client import Client
from pystac_client.exceptions import APIError
import planetary_computer as pc
import requests
from tqdm import tqdm

try:
    import geopandas as gpd
    HAVE_GEOPANDAS = True
except ImportError:
    HAVE_GEOPANDAS = False

# -----------------------------
# GDAL / network tuning (reused from Stac_request_sentinel2.py)
# -----------------------------
os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
os.environ["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"] = ".tif,.tiff"
os.environ["GDAL_HTTP_MERGE_CONSECUTIVE_RANGES"] = "YES"
os.environ["GDAL_CACHEMAX"] = "512"
os.environ["GDAL_HTTP_VERSION"] = "2"
os.environ["VSI_CACHE"] = "TRUE"
os.environ["CPL_VSIL_CURL_CACHE_SIZE"] = "200000000"

# -----------------------------
# CONFIG
# -----------------------------

YEAR = 2025
SEASON_START = "07-15"
SEASON_END = "09-25"       # 72-day window, matches build_gee_inference_tiles.py

SCL_CLEAR_CLASSES = np.array([2, 4, 5, 6, 7], dtype=np.int16)  # water included - see module docstring

# Only what the deployed 8-feature model needs (+ SCL for masking).
BAND_ASSETS = ["B02", "B03", "B04", "B08", "B8A", "SCL"]

CRS = "EPSG:3057"           # Icelandic national grid, matches training/GEE
NATIVE_PIXEL_SIZE = 10.0    # working resolution for compositing
PATCH_SCALE_M = 50          # final output resolution - matches training patches
BLOCK = int(PATCH_SCALE_M / NATIVE_PIXEL_SIZE)  # 5x5 10m pixels per 50m cell

TILE_SIZE_M = 20000         # 20km tiles - see module docstring for why this
                             # is much smaller than the GEE version's 100km
TILE_PIXELS = int(TILE_SIZE_M / NATIVE_PIXEL_SIZE)  # 2000x2000 at 10m native

MAX_ITEMS_SAFETY = 300      # per-tile scene search cap - a 20km tile can
                             # still span more than one MGRS tile's footprint

BAND_READ_WORKERS = 6       # thread pool size for per-scene band reads -
                             # matches Stac_request_sentinel2.py's pattern.
                             # Without this, reading ~100+ scenes fully
                             # sequentially (one network round-trip at a
                             # time) with no progress output looked like
                             # the script had hung for many minutes.

# Iceland boundary for land-intersection filtering (optional). If not
# provided, ALL tiles in the bounding box are processed, including ocean
# - correct but wasteful. Point this at any vector file geopandas can
# read (shapefile, GeoJSON, etc.) covering Iceland's coastline.
ICELAND_BOUNDARY_PATH = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\data\iceland_boundary.geojson"

# Local DEM, already produced by dem_derivatives.R / used throughout this
# project - reused here rather than re-deriving anything.
DEM_ELEVATION_PATH = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs_dem_10m\dem_10m.tif"
DEM_SLOPE_PATH = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs_dem_10m\slope.tif"

OUT_DIR = r"C:\Users\jay.philip.INNRA\Desktop\erosion mapping2\outputs\pc_inference_tiles"
LOG_PATH = os.path.join(OUT_DIR, "_run_log.csv")

os.makedirs(OUT_DIR, exist_ok=True)

# Rough Iceland bounding box (WGS84) - used to build the tile grid before
# any boundary-file filtering.
ICELAND_BBOX_WGS84 = (-24.55, 63.28, -13.49, 66.57)  # lon_min, lat_min, lon_max, lat_max

MAX_RETRIES = 5
BASE_DELAY = 2.0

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


# -----------------------------
# RETRY WRAPPER (reused pattern from Stac_request_sentinel2.py)
# -----------------------------
def retry_call(fn, *args, label="", max_retries=MAX_RETRIES, **kwargs):
    last_exc = None
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except RETRYABLE_EXCEPTIONS as e:
            last_exc = e
            delay = BASE_DELAY * (2 ** attempt) + random.uniform(0, 1.0)
            print(f"[retry] {label} attempt {attempt + 1}/{max_retries} "
                  f"failed: {e!r}. Sleeping {delay:.1f}s")
            time.sleep(delay)
    raise last_exc


# -----------------------------
# PB 04.00 HARMONIZATION (verbatim from Stac_request_sentinel2.py)
# -----------------------------
BASELINE_OFFSET_CUTOFF = "04.00"
BOA_ADD_OFFSET = -1000


def needs_baseline_harmonization(item):
    baseline = item.properties.get("s2:processing_baseline")
    if baseline is not None:
        try:
            return float(baseline) >= float(BASELINE_OFFSET_CUTOFF)
        except ValueError:
            pass
    cutoff_date = dt.date(2022, 1, 25)
    item_date = item.datetime.date() if item.datetime else None
    return item_date is not None and item_date >= cutoff_date


# -----------------------------
# AUDIT LOG
# -----------------------------
LOG_FIELDS = ["tile_name", "status", "n_scenes", "n_scenes_failed", "error", "timestamp"]


def load_log():
    completed = {}
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                completed[row["tile_name"]] = row["status"]
    return completed


def append_log(row):
    write_header = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# -----------------------------
# TILE GRID
# -----------------------------
def build_tile_grid():
    transformer = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    lon_min, lat_min, lon_max, lat_max = ICELAND_BBOX_WGS84
    corners_x, corners_y = transformer.transform(
        [lon_min, lon_max, lon_min, lon_max], [lat_min, lat_min, lat_max, lat_max]
    )
    x_min, x_max = min(corners_x) - TILE_SIZE_M, max(corners_x) + TILE_SIZE_M
    y_min, y_max = min(corners_y) - TILE_SIZE_M, max(corners_y) + TILE_SIZE_M

    x_edges = np.arange(x_min, x_max, TILE_SIZE_M)
    y_edges = np.arange(y_min, y_max, TILE_SIZE_M)

    all_tiles = []
    for i, x0 in enumerate(x_edges):
        for j, y0 in enumerate(y_edges):
            all_tiles.append((i, j, x0, y0))

    print(f"Candidate tile grid: {len(x_edges)} x {len(y_edges)} = {len(all_tiles)} "
          f"tiles ({TILE_SIZE_M/1000:.0f}km each) before land-intersection filtering")

    if HAVE_GEOPANDAS and os.path.exists(ICELAND_BOUNDARY_PATH):
        boundary = gpd.read_file(ICELAND_BOUNDARY_PATH).to_crs(CRS)
        boundary_union = boundary.geometry.union_all()
        from shapely.geometry import box as shapely_box
        surviving = [
            (i, j, x0, y0) for (i, j, x0, y0) in all_tiles
            if shapely_box(x0, y0, x0 + TILE_SIZE_M, y0 + TILE_SIZE_M).intersects(boundary_union)
        ]
        print(f"Tiles intersecting land (via {ICELAND_BOUNDARY_PATH}): "
              f"{len(surviving)} / {len(all_tiles)}")
        return surviving
    else:
        print(f"WARNING: no Iceland boundary file found at {ICELAND_BOUNDARY_PATH} "
              f"(or geopandas/shapely unavailable) - processing ALL {len(all_tiles)} "
              f"bounding-box tiles, including ocean. Correct but wasteful; provide "
              f"a boundary file to filter these out.")
        return all_tiles


# -----------------------------
# STAC SEARCH FOR ONE TILE
# -----------------------------
def get_items_for_tile(x0, y0):
    left, bottom = x0, y0
    right, top = x0 + TILE_SIZE_M, y0 + TILE_SIZE_M
    bbox_wgs84 = transform_bounds(CRS, "EPSG:4326", left, bottom, right, top)

    def _search():
        search = client.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox_wgs84,
            datetime=f"{YEAR}-{SEASON_START}T00:00:00Z/{YEAR}-{SEASON_END}T23:59:59Z",
            max_items=MAX_ITEMS_SAFETY,
        )
        return list(search.items())

    try:
        items = retry_call(_search, label=f"search(tile {x0},{y0})")
        return items, "ok"
    except RETRYABLE_EXCEPTIONS as e:
        return [], f"failed: {e!r}"


# -----------------------------
# READ ONE BAND FOR ONE SCENE, WARPED ONTO THE TILE'S FIXED GRID
# -----------------------------
def _read_band(href, ref_transform, resampling, dst_nodata):
    with rasterio.open(href) as src:
        with WarpedVRT(
            src,
            crs=CRS,
            transform=ref_transform,
            width=TILE_PIXELS,
            height=TILE_PIXELS,
            resampling=resampling,
            src_nodata=src.nodata,
            nodata=dst_nodata,
        ) as vrt:
            return vrt.read(1, out_dtype="float32")


def read_band_on_tile_grid(href, ref_transform, resampling, dst_nodata, label=""):
    return retry_call(_read_band, href, ref_transform, resampling, dst_nodata,
                       label=f"band_read({label})")


# -----------------------------
# BLOCK-MEAN AGGREGATION 10m -> 50m (numpy equivalent of GEE's
# reduceResolution(mean)) - matches training's non-overlapping patch mean.
# -----------------------------
def block_mean(arr_2d, block=BLOCK):
    h, w = arr_2d.shape
    assert h % block == 0 and w % block == 0, "tile size must be a multiple of the block size"
    reshaped = arr_2d.reshape(h // block, block, w // block, block)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN block -> NaN, expected
        return np.nanmean(reshaped, axis=(1, 3))


def block_max(arr_2d, block=BLOCK):
    h, w = arr_2d.shape
    reshaped = arr_2d.reshape(h // block, block, w // block, block)
    return np.nanmax(reshaped, axis=(1, 3))


# -----------------------------
# PROCESS ONE TILE
# -----------------------------
def process_tile(i, j, x0, y0, elev_src, slope_src):
    tile_name = f"iceland_features_2025_tile_{i:03d}_{j:03d}"
    left = x0
    top = y0 + TILE_SIZE_M
    ref_transform = from_origin(left, top, NATIVE_PIXEL_SIZE, NATIVE_PIXEL_SIZE)

    items, search_status = get_items_for_tile(x0, y0)
    if search_status != "ok":
        return dict(status="failed", n_scenes=0, n_scenes_failed=0, error=search_status)

    n_time = len(items)
    print(f"  {tile_name}: {n_time} scenes found, reading SCL...")
    if n_time == 0:
        # No scenes at all - write an all-empty tile so the tile grid has
        # no silent holes, same approach as the GEE script.
        _write_empty_tile(tile_name, ref_transform, elev_src, slope_src)
        return dict(status="no_data", n_scenes=0, n_scenes_failed=0, error="")

    # -----------------------------
    # PASS 1: SCL across all scenes -> clear_mask (time, H, W) bool.
    # Read once, kept in memory for the rest of this tile - this is the
    # only (n_scenes, H, W) array we hold at once, at bool/int16 size,
    # not float32 - manageable even for a few hundred scenes at 2000x2000.
    #
    # THREADED across scenes: rasterio releases the GIL during I/O, so
    # this is a real speedup, not just cosmetic - matches the pattern
    # already proven in Stac_request_sentinel2.py. Sequential reads here
    # (one network round-trip at a time, up to MAX_ITEMS_SAFETY=300
    # scenes, with no per-scene output) were the actual cause of the
    # script appearing to hang with no console output for many minutes.
    # -----------------------------
    scl_stack = np.full((n_time, TILE_PIXELS, TILE_PIXELS), 0, dtype=np.int16)
    n_scenes_failed = 0
    last_error = ""
    valid_scene_mask = np.ones(n_time, dtype=bool)

    def _read_scl(t):
        item = items[t]
        signed = pc.sign(item)
        assets = signed.assets
        if "SCL" not in assets:
            raise KeyError("SCL asset missing")
        arr = read_band_on_tile_grid(
            assets["SCL"].href, ref_transform, Resampling.nearest, 0,
            label=f"{tile_name}_scene{t}_SCL",
        ).astype(np.int16)
        return t, arr

    with ThreadPoolExecutor(max_workers=BAND_READ_WORKERS) as pool:
        futures = {pool.submit(_read_scl, t): t for t in range(n_time)}
        for fut in tqdm(as_completed(futures), total=n_time, desc=f"{tile_name} SCL", leave=False):
            t = futures[fut]
            try:
                t, arr = fut.result()
                scl_stack[t] = arr
            except RETRYABLE_EXCEPTIONS as e:
                valid_scene_mask[t] = False
                n_scenes_failed += 1
                last_error = repr(e)
            except KeyError:
                valid_scene_mask[t] = False
                n_scenes_failed += 1

    clear_mask = np.isin(scl_stack, SCL_CLEAR_CLASSES) & valid_scene_mask[:, None, None]
    del scl_stack  # free before reading spectral bands

    # -----------------------------
    # PASS 2: ONE CONTINUOUS BAND AT A TIME - read across all scenes
    # (threaded, same reasoning as pass 1), harmonize, mask, median,
    # discard. Never holds more than one band's (n_scenes, H, W) float32
    # array in memory at once - threading parallelizes the I/O filling
    # that single array, it doesn't hold multiple bands simultaneously.
    # -----------------------------
    composite = {}
    for band in ["B02", "B03", "B04", "B08", "B8A"]:
        print(f"  {tile_name}: reading {band} across {n_time} scenes...")
        band_stack = np.full((n_time, TILE_PIXELS, TILE_PIXELS), np.nan, dtype=np.float32)

        def _read_band_for_scene(t, band=band):
            if not valid_scene_mask[t]:
                return t, None
            item = items[t]
            signed = pc.sign(item)
            assets = signed.assets
            if band not in assets:
                return t, None
            arr = read_band_on_tile_grid(
                assets[band].href, ref_transform, Resampling.bilinear, np.nan,
                label=f"{tile_name}_scene{t}_{band}",
            )
            if needs_baseline_harmonization(item):
                arr = arr + BOA_ADD_OFFSET
                arr = np.clip(arr, 0, None)
            return t, arr

        with ThreadPoolExecutor(max_workers=BAND_READ_WORKERS) as pool:
            futures = {pool.submit(_read_band_for_scene, t): t for t in range(n_time)}
            for fut in tqdm(as_completed(futures), total=n_time, desc=f"{tile_name} {band}", leave=False):
                t = futures[fut]
                try:
                    t, arr = fut.result()
                    if arr is not None:
                        band_stack[t] = arr
                except RETRYABLE_EXCEPTIONS as e:
                    last_error = repr(e)

        band_stack = np.where(clear_mask, band_stack, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            composite[band] = np.nanmedian(band_stack, axis=0) / 10000.0  # scale to reflectance
        del band_stack

    # NDVI at native 10m, from the masked-median composite (matches
    # training order - NDVI computed BEFORE spatial aggregation)
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = (composite["B08"] - composite["B04"]) / (composite["B08"] + composite["B04"] + 1e-6)

    # Gap flag at native 10m: pixel had zero clear observations anywhere
    # in the whole series
    gap_10m = (clear_mask.sum(axis=0) == 0).astype(np.float32)
    del clear_mask

    # -----------------------------
    # AGGREGATE TO 50m PATCH CELLS (block mean, matching training exactly
    # - see block_mean() docstring)
    # -----------------------------
    feature_order = ["S2_R_mean", "S2_G_mean", "S2_B_mean", "S2_NIR_mean",
                      "S2_NIR8A_mean", "S2_NDVI_mean", "elevation_mean", "slope_mean"]

    r_50 = block_mean(composite["B04"])
    g_50 = block_mean(composite["B03"])
    b_50 = block_mean(composite["B02"])
    nir_50 = block_mean(composite["B08"])
    nir8a_50 = block_mean(composite["B8A"])
    ndvi_50 = block_mean(ndvi)
    data_source_50 = block_max(gap_10m)  # worst-case-wins: any empty 10m pixel -> whole cell flagged

    # Terrain, read directly at the tile's footprint and block-averaged
    # the same way (reused DEM, no re-derivation)
    elev_10m = elev_src.read(1, window=rasterio.windows.from_bounds(
        left, y0, x0 + TILE_SIZE_M, top, transform=elev_src.transform
    ), boundless=True, fill_value=np.nan, out_shape=(TILE_PIXELS, TILE_PIXELS),
        resampling=Resampling.bilinear)
    slope_10m = slope_src.read(1, window=rasterio.windows.from_bounds(
        left, y0, x0 + TILE_SIZE_M, top, transform=slope_src.transform
    ), boundless=True, fill_value=np.nan, out_shape=(TILE_PIXELS, TILE_PIXELS),
        resampling=Resampling.bilinear)
    elevation_50 = block_mean(elev_10m)
    slope_50 = block_mean(slope_10m)

    features = np.stack(
        [r_50, g_50, b_50, nir_50, nir8a_50, ndvi_50, elevation_50, slope_50, data_source_50],
        axis=0,
    ).astype(np.float32)

    out_transform = from_origin(left, top, PATCH_SCALE_M, PATCH_SCALE_M)
    out_path = os.path.join(OUT_DIR, f"{tile_name}.tif")
    with rasterio.open(
        out_path, "w", driver="GTiff", height=features.shape[1], width=features.shape[2],
        count=features.shape[0], dtype="float32", crs=CRS, transform=out_transform,
        compress="lzw",
    ) as dst:
        for b in range(features.shape[0]):
            dst.write(features[b], b + 1)
        dst.descriptions = tuple(feature_order + ["DATA_SOURCE"])

    return dict(status="success", n_scenes=n_time, n_scenes_failed=n_scenes_failed, error=last_error)


def _write_empty_tile(tile_name, ref_transform, elev_src, slope_src):
    """No scenes at all for this tile - write an all-gap-flagged tile so
    the output grid has no silent holes, matching the GEE script's
    behavior of always producing a file per tile."""
    out_pixels = TILE_PIXELS // BLOCK
    features = np.full((9, out_pixels, out_pixels), np.nan, dtype=np.float32)
    features[8] = 1.0  # DATA_SOURCE = empty everywhere
    left = ref_transform.c
    top = ref_transform.f
    out_transform = from_origin(left, top, PATCH_SCALE_M, PATCH_SCALE_M)
    out_path = os.path.join(OUT_DIR, f"{tile_name}.tif")
    with rasterio.open(
        out_path, "w", driver="GTiff", height=out_pixels, width=out_pixels,
        count=9, dtype="float32", crs=CRS, transform=out_transform, compress="lzw",
    ) as dst:
        for b in range(9):
            dst.write(features[b], b + 1)


# -----------------------------
# RUN
# -----------------------------
def main():
    tiles = build_tile_grid()
    completed = load_log()
    terminal_statuses = {"success", "no_data"}

    print(f"Loaded log: {len(completed)} previously-attempted tiles.")

    elev_src = rasterio.open(DEM_ELEVATION_PATH)
    slope_src = rasterio.open(DEM_SLOPE_PATH)

    n_ok = 0
    try:
        for i, j, x0, y0 in tqdm(tiles):
            tile_name = f"iceland_features_2025_tile_{i:03d}_{j:03d}"
            if completed.get(tile_name) in terminal_statuses:
                continue

            try:
                result = process_tile(i, j, x0, y0, elev_src, slope_src)
            except Exception as e:
                result = dict(status="failed", n_scenes=0, n_scenes_failed=0, error=repr(e))
                print(f"[FAILED] {tile_name}: {e!r}")

            result["tile_name"] = tile_name
            result["timestamp"] = dt.datetime.now(dt.timezone.utc).isoformat()
            append_log(result)
            completed[tile_name] = result["status"]
            if result["status"] == "success":
                n_ok += 1
    finally:
        elev_src.close()
        slope_src.close()

    statuses = {}
    for s in completed.values():
        statuses[s] = statuses.get(s, 0) + 1
    print(f"\nDONE. {n_ok} tiles written this run. Status summary across all tiles: {statuses}")
    if statuses.get("failed", 0) > 0:
        print("Rerun this script to retry 'failed' tiles - already-resolved tiles are skipped.")


if __name__ == "__main__":
    main()