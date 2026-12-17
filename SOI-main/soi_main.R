# =============================================================================
# soi_main.R - run the SOI-main repository from R
#
# Zhao et al. (2026) Spatial occupancy index of tree crown. RSE 335, 115277.
# The original repo .py files are untouched; soi_main.py drives them headless.
#
# R starts Python as a separate program (like typing `python` in cmd) and reads
# the result back. Python is never loaded inside R, so DLL clashes between R
# and open3d ("DLL load failed while importing pybind") cannot happen, and no
# reticulate / virtualenv is needed. Base R only.
#
# Quick start --------------------------------------------------------------
#   source("C:/Users/rads0001/SOI-main/soi_main.R")
#   soi_install_local_python("C:/Users/rads0001/SOI-main")  # once: private
#                                   # Python + packages in SOI-main/python/
#   soi_init("C:/Users/rads0001/SOI-main")        # uses SOI-main/python if present
#
#   r <- soi_crown("D:/crowns/tree_12.las",       # .las/.laz or lidR LAS object
#                  n_unit = 850,                  # plot mean density, pts/m3
#                  plot_mean_intensity = 1320)    # plot mean intensity
#   r$SOI_sum
#
#   res <- soi_batch(list.files("D:/crowns", "\\.la[sz]$", full.names = TRUE))
# =============================================================================

.soi <- new.env(parent = emptyenv())

.soi_py_packages <- c("numpy", "scipy", "pandas", "laspy[lazrs]", "open3d",
                      "trimesh", "alphashape", "scikit-learn", "matplotlib")

.soi_q <- function(x) shQuote(x, type = if (.Platform$OS.type == "windows") "cmd" else "sh")

.soi_run <- function(args, verbose = TRUE) {
  out <- if (verbose) "" else TRUE
  res <- system2(.soi$python, c(.soi_q(.soi$script), args),
                 stdout = out, stderr = out)
  status <- if (is.character(res)) attr(res, "status") else res
  if (!is.null(status) && !identical(as.integer(status), 0L)) {
    msg <- if (is.character(res)) paste(tail(res, 15), collapse = "\n") else ""
    stop("Python exited with status ", status, "\n", msg, call. = FALSE)
  }
  invisible(res)
}

.soi_local_python <- function(repo_dir) file.path(repo_dir, "python", "python.exe")

#' Put a private, portable Python inside the project: <repo_dir>/python/
#' (Windows "embeddable" Python from python.org + pip + the packages).
#' Nothing is installed system-wide; delete the folder to remove it.
#' msvc-runtime puts the MS C++ DLLs that open3d needs into that folder too.
soi_install_local_python <- function(repo_dir, version = "3.12.10",
                                     packages = c(.soi_py_packages, "msvc-runtime"),
                                     force = FALSE) {
  if (.Platform$OS.type != "windows") stop("The embeddable Python is Windows-only")
  repo_dir <- normalizePath(repo_dir, winslash = "/", mustWork = TRUE)
  dest <- file.path(repo_dir, "python")
  py <- .soi_local_python(repo_dir)
  if (dir.exists(dest) && force) unlink(dest, recursive = TRUE)
  old_to <- options(timeout = max(1200, getOption("timeout")))
  on.exit(options(old_to), add = TRUE)

  if (!file.exists(py)) {
    zip <- file.path(tempdir(), sprintf("python-%s-embed-amd64.zip", version))
    url <- sprintf("https://www.python.org/ftp/python/%s/python-%s-embed-amd64.zip",
                   version, version)
    message("Downloading ", url)
    utils::download.file(url, zip, mode = "wb")
    dir.create(dest, showWarnings = FALSE)
    utils::unzip(zip, exdir = dest)
    # enable site-packages (disabled by default in the embeddable build)
    pth <- list.files(dest, pattern = "\\._pth$", full.names = TRUE)
    l <- readLines(pth)
    l <- sub("^#\\s*import site", "import site", l)
    if (!any(l == "Lib/site-packages")) l <- c(l, "Lib/site-packages")
    writeLines(l, pth)
    gp <- file.path(tempdir(), "get-pip.py")
    utils::download.file("https://bootstrap.pypa.io/get-pip.py", gp, mode = "wb")
    st <- system2(py, c(.soi_q(gp), "--no-warn-script-location"))
    if (st != 0) stop("get-pip.py failed (status ", st, ")")
  }
  message("Installing packages into ", dest)
  st <- system2(py, c("-m", "pip", "install", "--no-warn-script-location",
                      .soi_q(packages)))
  if (st != 0) stop("pip failed (status ", st, ")")
  message("Done. soi_init() will now use ", py)
  invisible(py)
}

#' Point R at the repo and at a Python executable.
#' @param python NULL = use <repo_dir>/python/python.exe if it exists (see
#'               soi_install_local_python()), otherwise "python" from PATH.
#'               Or give "python" / a full path to python.exe.
#' @param check  run `soi_main.py check` to test all imports
soi_init <- function(repo_dir, python = NULL, check = TRUE) {
  repo_dir <- normalizePath(repo_dir, winslash = "/", mustWork = TRUE)
  script <- file.path(repo_dir, "soi_main.py")
  if (!file.exists(script)) stop("soi_main.py not found in ", repo_dir)
  if (is.null(python))
    python <- if (file.exists(.soi_local_python(repo_dir))) .soi_local_python(repo_dir) else "python"
  py <- Sys.which(python)
  if (!nzchar(py)) py <- python
  .soi$python <- unname(py)
  .soi$script <- script
  .soi$repo_dir <- repo_dir
  message("Using Python: ", .soi$python)
  if (check) {
    ok <- tryCatch({ .soi_run(c("check", "--repo", .soi_q(repo_dir)), verbose = TRUE); TRUE },
                   error = function(e) { message(conditionMessage(e)); FALSE })
    if (!ok) message("Import check failed. If packages are missing run ",
                     "soi_install_packages(); if open3d fails with a DLL error ",
                     "install the latest Microsoft Visual C++ Redistributable (x64).")
  }
  invisible(TRUE)
}

#' pip-install the dependencies into the Python chosen in soi_init().
soi_install_packages <- function() {
  if (is.null(.soi$python)) stop("Run soi_init(repo_dir) first.")
  st <- system2(.soi$python, c("-m", "pip", "install", .soi_q(.soi_py_packages)))
  if (st != 0) stop("pip failed (status ", st, ")")
  invisible(TRUE)
}

.soi_check <- function() if (is.null(.soi$script)) stop("Run soi_init(repo_dir) first.")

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
  csv <- tempfile(fileext = ".csv")
  on.exit(unlink(csv), add = TRUE)
  num <- function(flag, v) if (is.null(v)) NULL else c(flag, format(v, digits = 15))
  args <- c("crown", .soi_q(f), "--repo", .soi_q(.soi$repo_dir),
            num("--n_unit", n_unit),
            num("--plot_mean_intensity", plot_mean_intensity),
            num("--poisson_depth", as.integer(poisson_depth)),
            num("--alpha_max", alpha_max), num("--alpha_min", alpha_min),
            num("--alpha_step", alpha_step), num("--voxel_size", voxel_size),
            num("--kde_bandwidth_factor", kde_bandwidth_factor),
            num("--kde_pixel_size", kde_pixel_size),
            "--csv_out", .soi_q(csv))
  if (!is.null(out_dir)) {
    dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
    args <- c(args, "--out_dir", .soi_q(normalizePath(out_dir, winslash = "/")))
  }
  if (save_plots) args <- c(args, "--save_plots")
  if (!verbose) args <- c(args, "--quiet")
  .soi_run(args, verbose = verbose)
  utils::read.csv(csv, stringsAsFactors = FALSE)
}

#' The repo's SOI combination (Calculating_the_SOI.py). Vectorised.
soi_combine <- function(A, B, H, C) {
  .soi_check()
  fin <- tempfile(fileext = ".csv"); fout <- tempfile(fileext = ".csv")
  on.exit(unlink(c(fin, fout)), add = TRUE)
  utils::write.csv(data.frame(A = A, B = B, H = H, C = C), fin, row.names = FALSE)
  .soi_run(c("combine", .soi_q(fin), .soi_q(fout), "--repo", .soi_q(.soi$repo_dir)),
           verbose = FALSE)
  utils::read.csv(fout)[, c("SOI_sum", "SOI_multiply", "SOI_log", "SOI_exp")]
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
