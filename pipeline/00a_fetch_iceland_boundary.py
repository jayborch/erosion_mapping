"""
00a_fetch_iceland_boundary.py — one-time helper: downloads Natural Earth's
10m admin-0 country boundaries and saves Iceland's coastline to config.ICELAND_BOUNDARY,
used by 08_train_rf_model.py (block map) and 09_build_inference_tiles_pc.py
(land-tile filtering).

Run this once before 09_build_inference_tiles_pc.py. Without it, that
script processes every bounding-box tile including ocean - correct but
wasteful (per your last run: 630 tiles instead of roughly the subset
that's actually land).
"""

import os
import requests
import geopandas as gpd

import config  # all file paths live in pipeline/config.py

# Public domain, Natural Earth 10m admin-0 countries - fine enough
# resolution to resolve Iceland's fjord-heavy coastline reasonably well
# (the 110m version would be too coarse and either clip real land tiles
# or fail to exclude ocean cleanly).
SOURCE_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
    "master/geojson/ne_10m_admin_0_countries.geojson"
)

OUT_PATH = config.ICELAND_BOUNDARY

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

print(f"Downloading {SOURCE_URL} ...")
resp = requests.get(SOURCE_URL, timeout=120)
resp.raise_for_status()

tmp_path = OUT_PATH + ".src.geojson"
with open(tmp_path, "wb") as f:
    f.write(resp.content)

print("Loading and filtering to Iceland...")
world = gpd.read_file(tmp_path)

# Try a few possible field names/values, since Natural Earth's exact
# column names have shifted slightly across releases.
iceland = None
for field, value in [("ISO_A3", "ISL"), ("ADMIN", "Iceland"), ("NAME", "Iceland"),
                      ("SOVEREIGNT", "Iceland")]:
    if field in world.columns:
        match = world[world[field] == value]
        if len(match) > 0:
            iceland = match
            break

if iceland is None or len(iceland) == 0:
    raise RuntimeError(
        "Could not find Iceland in the downloaded dataset - inspect "
        f"columns manually: {list(world.columns)}"
    )

iceland.to_file(OUT_PATH, driver="GeoJSON")
os.remove(tmp_path)

print(f"Saved Iceland boundary to {OUT_PATH}")
print(f"Geometry type: {iceland.geometry.iloc[0].geom_type}, "
      f"bounds: {iceland.total_bounds}")
