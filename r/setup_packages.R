args <- commandArgs(trailingOnly = TRUE)
project_root <- if (length(args)) args[[1]] else getwd()
library_dir <- if (length(args) >= 2L) args[[2]] else file.path(project_root, ".r-library")
dir.create(library_dir, recursive = TRUE, showWarnings = FALSE)
r_minor <- paste(R.version$major, strsplit(R.version$minor, ".", fixed = TRUE)[[1]][1], sep = ".")
user_library <- file.path(Sys.getenv("LOCALAPPDATA"), "R", "win-library", r_minor)
.libPaths(unique(c(
  normalizePath(library_dir, winslash = "/", mustWork = FALSE),
  normalizePath(user_library, winslash = "/", mustWork = FALSE),
  .libPaths()
)))
options(repos = c(CRAN = "https://cloud.r-project.org"))

required <- c("brms", "rstan", "StanHeaders", "posterior", "matrixStats")
loadable <- vapply(required, requireNamespace, logical(1), quietly = TRUE)
if (any(!loadable)) {
  message("Installing QuakeLiq R packages and missing dependencies into: ", library_dir)
  install.packages(
    required[!loadable],
    lib = library_dir,
    dependencies = c("Depends", "Imports", "LinkingTo")
  )
}

load_failures <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(load_failures)) {
  stop("R packages remain unavailable after installation: ", paste(load_failures, collapse = ", "))
}
message("QuakeLiq R environment is ready.")
message("brms version: ", as.character(utils::packageVersion("brms")))
message("rstan version: ", as.character(utils::packageVersion("rstan")))
message("StanHeaders version: ", as.character(utils::packageVersion("StanHeaders")))
