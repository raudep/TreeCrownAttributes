###############################################################################
# Main.R  -  Spatial Occupancy Index (SOI) for individual tree crowns
#
#   For every single-tree point cloud in a folder, it calls soi_crown() (an R
#   wrapper around the Python code from https://github.com/zyt18835425906/SOI)
#   and collects the results in one table (CSV).
#
# Before running this script you need
#   1. Trees already segmented: one .las/.laz file per tree.
#   2. Leaf/wood already separated (see the LeafWoodSep folder / LeWoS).
#      This script reads the LEAF files (pattern "_leaf.laz" below).
#   3. The SOI-main folder (with soi_main.R) somewhere on your computer.
#
# Workflow
#   Section 1  Settings          <- the ONLY part you should need to edit
#   Section 2  Packages
#   Section 3  Set up SOI (local Python)
#   Section 4  Plot-level parameters (mean intensity + point density)
#   Section 5  Loop over trees
#   Section 6  Save results
###############################################################################

# =============================================================================
# 1. SETTINGS  -  change these paths to your own folders
# =============================================================================

# Folder containing soi_main.R (the SOI code + local Python install)
soi_dir  <- "C:/Users/rads0001/SOI-main"

# Folder with the single-tree point clouds (already leaf/wood separated)
tree_dir <- "//storage-ume.slu.se/home$/rads0001/My Documents/TreeCrownAttributes/Data/Trees/Birch/"
tree_pattern <- "_leaf\\.laz$"   # must match the file names written by the leaf/wood step

# Folder with the PLOT-level point cloud (tiles or one file). Only used if you
# compute the plot parameters below (compute_plot_params = TRUE).
plot_dir <- "Y:/project/Asa/Plot"

# Where soi_crown() saves its per-tree outputs/figures, and the final table
out_dir  <- "Data/"
out_csv  <- "//storage-ume.slu.se/home$/rads0001/My Documents/TreeCrownAttributes/BIRCH_SOI_all points.csv"

# TRUE  = compute mean intensity and point density from the plot data (Section 4a)
# FALSE = use the fixed values in Section 4b (the ones I used for my birch plot)
compute_plot_params <- FALSE

# Number of cores for the plot-level statistics
n_workers <- 4


# =============================================================================
# 2. PACKAGES
# =============================================================================
library(lidR)       # reading LAS/LAZ and LAScatalog processing
library(tidyverse)  # data handling (bind_rows etc.)
library(future)     # parallel processing for catalog_apply()


# =============================================================================
# 3. SET UP SOI
# =============================================================================
# soi_main.R defines soi_install_local_python(), soi_init() and soi_crown().
source(file.path(soi_dir, "soi_main.R"))

# Run ONCE (first time only): installs a local Python version that works with
# the SOI repo code. After it has been installed, keep this line commented out.
# soi_install_local_python(soi_dir)

# Run every session: points R to that local Python + the SOI code
soi_init(soi_dir)


# =============================================================================
# 4. PLOT-LEVEL PARAMETERS
# =============================================================================
# soi_crown() needs two plot-level values:
#   - plot_mean_intensity : mean return intensity of the plot point cloud
#   - n_unit              : point density in points per CUBIC metre (pts/m3)
#
# Check the SOI paper for exactly which points these should be computed from
# (all points? vegetation only? leaf only?) and keep it consistent with what
# you feed to soi_crown(). For my plot the mean intensity changed a lot:
#   all points = 17.75, crown points only = 13.56.

if (compute_plot_params) {

  # --- 4a. Compute from the plot data --------------------------------------
  ctg <- readLAScatalog(plot_dir)

  # Point density (pts/m3) = total number of points / volume of the bounding box
  # (x range * y range * z range). Uses the LAS headers only, so it is fast.
  # NB: the bounding box includes empty air, and a few noise points far
  # above/below the canopy will inflate the z range -> check Min.Z / Max.Z.
  n_points <- sum(ctg$Number.of.point.records)
  bbox_vol <- (max(ctg$Max.X) - min(ctg$Min.X)) *
    (max(ctg$Max.Y) - min(ctg$Min.Y)) *
    (max(ctg$Max.Z) - min(ctg$Min.Z))
  n_unit   <- n_points / bbox_vol

  # Mean intensity: read the plot in small chunks (in parallel) and sum
  # intensity and point count per chunk.
  opt_select(ctg)       <- "i"   # read only intensity (xyz are always read)
  opt_chunk_size(ctg)   <- 20    # 20 m x 20 m chunks
  opt_chunk_buffer(ctg) <- 0     # no buffer, so no point is counted twice
  opt_progress(ctg)     <- TRUE
  # opt_filter(ctg)     <- "-drop_class 2"   # uncomment to exclude ground points

  plan(multisession, workers = n_workers)
  stats <- catalog_apply(ctg, function(chunk) {
    las <- readLAS(chunk)
    if (is.empty(las)) return(NULL)
    c(n = npoints(las), sumI = sum(as.numeric(las$Intensity)))
  })
  plan(sequential)

  stats <- do.call(rbind, stats)
  Ibar  <- sum(stats[, "sumI"]) / sum(stats[, "n"])

} else {

  # --- 4b. Fixed values from my birch plot ----------------------------------
  # n_unit = 127,989,677 points / (61.29 m * 59.86 m * 32.91 m) = 1060.08 pts/m3
  n_unit <- 1060.084
  Ibar   <- 17.75319    # all points
  # Ibar <- 13.55901    # crown points only
}

cat("Plot mean intensity:", round(Ibar, 3),
    "| point density:", round(n_unit, 2), "pts/m3\n")


# =============================================================================
# 5. LOOP OVER TREES
# =============================================================================
files <- list.files(tree_dir, pattern = tree_pattern, full.names = TRUE)
cat(length(files), "tree files found\n")

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

soi_list <- vector("list", length(files))

for (k in seq_along(files)) {
  f <- files[k]
  cat(sprintf("[%d/%d] %s\n", k, length(files), basename(f)))

  # tryCatch: if one tree fails, note it and move on instead of stopping
  soi_list[[k]] <- tryCatch({
    r <- soi_crown(f,                          # single-tree point cloud
                   n_unit              = n_unit,  # plot point density (pts/m3)
                   plot_mean_intensity = Ibar,    # plot mean intensity
                   out_dir             = out_dir, # where per-tree outputs go
                   save_plots          = TRUE)    # save diagnostic figures
    r <- as.data.frame(r)
    r$tree_file <- basename(f)                 # keep track of which tree is which
    r
  }, error = function(e) {
    warning("SOI failed for ", basename(f), ": ", conditionMessage(e))
    NULL
  })
}

SOI <- bind_rows(soi_list)


# =============================================================================
# 6. SAVE
# =============================================================================
write.csv(SOI, out_csv, row.names = FALSE)
cat("Done:", nrow(SOI), "trees written to", out_csv, "\n")
