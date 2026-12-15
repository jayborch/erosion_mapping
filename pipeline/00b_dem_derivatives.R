# =========================================================
# SAGA DEM PIPELINE (TERRA AGGREGATION + SAGA DERIVATIVES)
# =========================================================

library(terra)
library(RSAGA)

# =========================================================
# PATHS - set per machine via environment variables, e.g. in ~/.Renviron:
#   EROSION_PROJECT_ROOT=C:/Users/<you>/Desktop/erosion mapping2
#   SAGA_PATH=C:/Users/<you>/Desktop/utilities/saga-9.11.1_msw/saga-9.11.1_msw
# (mirrors pipeline/config.py on the Python side)
# =========================================================

project_root <- Sys.getenv("EROSION_PROJECT_ROOT", unset = NA)
saga_path    <- Sys.getenv("SAGA_PATH", unset = NA)
if (is.na(project_root)) stop("Set EROSION_PROJECT_ROOT (see header of this script)")
if (is.na(saga_path))    stop("Set SAGA_PATH (see header of this script)")

# =========================================================
# SAGA ENV
# =========================================================

saga_env <- rsaga.env(path = saga_path)

# =========================================================
# INPUT / OUTPUT
# =========================================================

dem_5m <- file.path(project_root, "data", "projected_DEM.tif")

out_dir <- file.path(project_root, "outputs_dem_10m")
dir.create(out_dir, showWarnings = FALSE)

dem_10m_tif <- file.path(out_dir, "dem_10m.tif")

dem_saga <- file.path(out_dir, "dem_10m.sdat")

slope     <- file.path(out_dir, "slope.sdat")
aspect    <- file.path(out_dir, "aspect.sdat")
plan_curv <- file.path(out_dir, "plan_curv.sdat")
prof_curv <- file.path(out_dir, "prof_curv.sdat")

flowacc   <- file.path(out_dir, "flowacc.sdat")
twi       <- file.path(out_dir, "twi.sdat")

# =========================================================
# STEP 1: READ + AGGREGATE 5m → 10m (TERRA)
# =========================================================

cat("\n[1/5] Reading and aggregating DEM with terra...\n")

dem <- rast(dem_5m)

# aggregate factor = 2 (5m → 10m)
dem_10m <- aggregate(
  dem,
  fact = 2,
  fun = mean,
  na.rm = TRUE
)

writeRaster(
  dem_10m,
  dem_10m_tif,
  overwrite = TRUE
)

cat("✔ 10m DEM created\n")

# =========================================================
# STEP 2: IMPORT INTO SAGA FORMAT
# =========================================================

cat("\n[2/5] Importing into SAGA format...\n")

rsaga.geoprocessor(
  lib = "io_gdal",
  module = "Import Raster",
  param = list(
    FILES  = dem_10m_tif,
    GRIDS = dem_saga
  ),
  env = saga_env
)

cat("✔ SAGA DEM ready\n")

# =========================================================
# STEP 3: MORPHOMETRY
# =========================================================

cat("\n[3/5] Morphometry...\n")

rsaga.geoprocessor(
  lib = "ta_morphometry",
  module = "Slope, Aspect, Curvature",
  param = list(
    ELEVATION = dem_saga,
    SLOPE     = slope,
    ASPECT    = aspect,
    C_PLAN    = plan_curv,
    C_PROF    = prof_curv
  ),
  env = saga_env
)

cat("✔ Morphometry done\n")

# =========================================================
# STEP 4: HYDROLOGY
# =========================================================

cat("\n[4/5] Hydrology...\n")

rsaga.geoprocessor(
  lib = "ta_hydrology",
  module = "Flow Accumulation (Top-Down)",
  param = list(
    ELEVATION = dem_saga,
    FLOW      = flowacc
  ),
  env = saga_env
)

rsaga.geoprocessor(
  lib = "ta_hydrology",
  module = "Topographic Wetness Index",
  param = list(
    SLOPE = slope,
    AREA = flowacc,
    TWI = twi
  ),
  env = saga_env
)

cat("✔ Hydrology done\n")

# =========================================================
# STEP 5: CHECK OUTPUTS
# =========================================================

cat("\n[5/5] Checking outputs...\n")

check_raster <- function(x) {
  r <- rast(x)
  cat(basename(x), "|", ncol(r), "x", nrow(r), "\n")
}


# get SAGA outputs
sdat_files <- list.files(
  out_dir,
  pattern = "\\.sdat$",
  full.names = TRUE
)

cat("Found", length(sdat_files), "SAGA grids\n")

if (length(sdat_files) == 0) {
  stop("No .sdat files found in folder")
}

for (i in seq_along(sdat_files)) {
  
  f <- sdat_files[i]
  
  cat("\nProcessing", i, "of", length(sdat_files), ":", basename(f), "\n")
  
  r <- rast(f)
  
  cat("  Loaded:", ncell(r), "cells\n")
  
  tif_file <- sub("\\.sdat$", ".tif", f)
  
  writeRaster(
    r,
    tif_file,
    overwrite = TRUE,
    gdal = c(
      "COMPRESS=DEFLATE",
      "PREDICTOR=2",
      "BIGTIFF=YES"
    )
  )
  
  cat("  Saved:", basename(tif_file), "\n")
}

cat("\nDONE ✔ All rasters converted\n")

###  Clean folder just keep tifs


# list everything in folder
all_files <- list.files(out_dir, full.names = TRUE)

# define what to KEEP
keep <- grepl("\\.tif$", all_files, ignore.case = TRUE)

# files to delete
to_delete <- all_files[!keep]

cat("Files to delete:\n")
print(to_delete)

# safety check
if (length(to_delete) == 0) {
  cat("\nNothing to delete — only TIFFs present.\n")
} else {
  
  # delete non-tif files
  file.remove(to_delete)
  
  cat("\nDeleted", length(to_delete), "files. Only TIFFs remain.\n")
}