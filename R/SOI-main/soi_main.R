# =============================================================================
# soi_main.R - run the SOI-main repository from R (via reticulate)
#
# Zhao et al. (2026) Spatial occupancy index of tree crown. RSE 335, 115277.
# The original repo .py files are untouched; soi_main.py drives them headless.
#
# Quick start --------------------------------------------------------------
#   source("C:/Users/rads0001/SOI-main/soi_main.R")
#   soi_setup()                                   # once: builds Python env "soi"
#   soi_init("C:/Users/rads0001/SOI-main")        # every new R session
#
#   # one crown (path to .las/.laz, or a lidR LAS object)
#   r <- soi_crown("D:/crowns/tree_12.las",
#                  n_unit = 850,                  # plot mean density, pts/m3
#                  plot_mean_intensity = 1320)    # plot mean intensity
#   r$SOI_sum
#
#   # many crowns of one plot: n_unit and plot intensity derived from them
#   res <- soi_batch(list.files("D:/crowns", "\\.la[sz]$", full.names = TRUE))
# =============================================================================

.soi <- new.env(parent = emptyenv())

.soi_py_packages <- c("numpy", "scipy", "pandas", "laspy[lazrs]", "open3d",
                      "trimesh", "alphashape", "scikit-learn", "matplotlib")

#' One-time setup of a Python virtualenv with the repo's dependencies.
soi_setup <- function(envname = "soi", python_version = "3.11") {
  if (!requireNamespace("reticulate", quietly = TRUE)) install.packages("reticulate")
  if (reticulate::virtualenv_exists(envname)) {
    message("virtualenv '", envname, "' exists; (re)installing packages")
    reticulate::virtualenv_install(envname, .soi_py_packages)
    return(invisible(envname))
  }
  py <- tryCatch(reticulate::virtualenv_starter(python_version),
                 error = function(e) NULL)
  if (is.null(py)) py <- reticulate::install_python(paste0(python_version, ":latest"))
  reticulate::virtualenv_create(envname, python = py, packages = .soi_py_packages)
  invisible(envname)
}

#' Bind R to the Python env and load the repo. Call once per R session,
#' before anything else in the session has started Python.
#' @param python optional path to a python executable (overrides envname)
soi_init <- function(repo_dir, envname = "soi", python = NULL, verbose = TRUE) {
  repo_dir <- normalizePath(repo_dir, winslash = "/", mustWork = TRUE)
  if (!file.exists(file.path(repo_dir, "soi_main.py")))
    stop("soi_main.py not found in ", repo_dir)
  if (!is.null(python)) reticulate::use_python(python, required = TRUE)
  else reticulate::use_virtualenv(envname, required = TRUE)
  .soi$py <- reticulate::import_from_path("soi_main", path = repo_dir, convert = TRUE)
  .soi$repo_dir <- repo_dir
  .soi$py$load_repo(repo_dir, verbose = verbose)  # imports the repo once
  invisible(TRUE)
}

.soi_check <- function() if (is.null(.soi$py)) stop("Run soi_init(repo_dir) first.")

.soi_as_df <- function(x) {
  x <- lapply(x, function(v) if (is.null(v)) NA else v)
  as.data.frame(x, stringsAsFactors = FALSE)
}

.soi_as_file <- function(x, tree_id = NULL) {
  if (is.character(x)) {
    if (!file.exists(x)) stop("File not found: ", x)
    return(normalizePath(x, winslash = "/"))
  }
  if (inherits(x, "LAS")) {
    if (!requireNamespace("lidR", quietly = TRUE)) stop("lidR needed for LAS objects")
    if (is.null(tree_id)) tree_id <- "crown"
    f <- file.path(tempdir(), paste0(tree_id, ".las"))
    lidR::writeLAS(x, f)
    return(normalizePath(f, winslash = "/"))
  }
  stop("x must be a file path or a lidR LAS object")
}

#' SOI for a single crown.
#'
#' @param x  path to a .las/.laz holding one segmented crown (trunk removed),
#'           or a lidR LAS object
#' @param n_unit plot reference point density (pts/m3), Eq. 6. NULL -> A and SOI = NA
#' @param plot_mean_intensity mean intensity of the plot points, Eq. 7.
#'           NULL -> B and SOI = NA
#' @param poisson_depth Poisson reconstruction depth (paper used 7-10 by species)
#' @param alpha_max,alpha_min,alpha_step alpha search grid, radius in m (paper: 10, -, 0.05)
#' @param voxel_size voxel size for points outside the alpha shape (paper: 0.02 m)
#' @param kde_bandwidth_factor gaussian_kde bw factor (paper reports 0.2)
#' @param kde_pixel_size entropy grid size in m (paper: 0.1)
#' @param out_dir optional folder for meshes (.ply), alpha-search curve and csv
#' @return one-row data.frame with A, B, H, C, SOI_* and intermediate values
soi_crown <- function(x, n_unit = NULL, plot_mean_intensity = NULL,
                      poisson_depth = 8L, alpha_max = 10, alpha_min = 0.05,
                      alpha_step = 0.05, voxel_size = 0.02,
                      kde_bandwidth_factor = 0.2, kde_pixel_size = 0.1,
                      out_dir = NULL, save_plots = FALSE, tree_id = NULL,
                      verbose = TRUE) {
  .soi_check()
  f <- .soi_as_file(x, tree_id)
  if (!is.null(out_dir)) {
    dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
    out_dir <- normalizePath(out_dir, winslash = "/")
  }
  r <- .soi$py$compute_soi_components(
    las_path = f, repo_dir = .soi$repo_dir,
    n_unit = n_unit, plot_mean_intensity = plot_mean_intensity,
    poisson_depth = as.integer(poisson_depth),
    alpha_max = alpha_max, alpha_min = alpha_min, alpha_step = alpha_step,
    voxel_size = voxel_size, kde_bandwidth_factor = kde_bandwidth_factor,
    kde_pixel_size = kde_pixel_size, out_dir = out_dir,
    save_plots = save_plots, verbose = verbose)
  .soi_as_df(r)
}

#' The repo's SOI combination (Calculating_the_SOI.py) for given components.
#' Vectorised over A, B, H, C.
soi_combine <- function(A, B, H, C) {
  .soi_check()
  out <- mapply(function(a, b, h, c) {
    if (any(is.na(c(a, b, h, c)))) return(c(SOI_sum = NA, SOI_multiply = NA,
                                             SOI_log = NA, SOI_exp = NA))
    unlist(lapply(.soi$py$combine_soi(a, b, h, c, .soi$repo_dir),
                  function(v) if (is.null(v)) NA else v))
  }, A, B, H, C)
  as.data.frame(t(out))
}

#' Several crowns from the same plot. If n_unit / plot_mean_intensity are
#' "auto", they are derived from the crowns themselves:
#'   n_unit              = mean over crowns of N_crown / V_optimal
#'   plot_mean_intensity = mean intensity over all crown points
#' Pass numbers instead if you have plot-level values (e.g. from the full plot).
soi_batch <- function(files, n_unit = "auto", plot_mean_intensity = "auto",
                      ..., verbose = FALSE) {
  .soi_check()
  rows <- lapply(files, function(f) {
    message("SOI: ", basename(f))
    tryCatch(soi_crown(f, n_unit = NULL, plot_mean_intensity = NULL, ...,
                       verbose = verbose),
             error = function(e) { warning(basename(f), ": ", conditionMessage(e)); NULL })
  })
  res <- do.call(rbind, rows[!vapply(rows, is.null, logical(1))])
  if (is.null(res)) stop("no crown succeeded")
  if (identical(n_unit, "auto")) n_unit <- mean(res$N_crown / res$V_optimal)
  if (identical(plot_mean_intensity, "auto"))
    plot_mean_intensity <- sum(res$mean_intensity_crown * res$N_crown) / sum(res$N_crown)
  res$n_unit <- n_unit
  res$plot_mean_intensity <- plot_mean_intensity
  res$A <- res$N_crown / (n_unit * res$V_optimal)                            # Eq. 6
  res$B <- (res$mean_intensity_crown - plot_mean_intensity) /
           (plot_mean_intensity * res$V_optimal)                             # Eq. 7
  soi <- soi_combine(res$A, res$B, res$H, res$C)
  res[names(soi)] <- soi
  res
}
