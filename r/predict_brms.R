args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 10L) {
  stop("Usage: predict_brms.R MODEL_RDS INPUT_BIN LC_BIN OUTPUT_BIN DRAW_METADATA N_ROWS N_DRAWS BATCH_SIZE SEED R_LIBRARY")
}

MODEL_RDS <- args[[1]]
INPUT_BIN <- args[[2]]
LC_BIN <- args[[3]]
OUTPUT_BIN <- args[[4]]
DRAW_METADATA <- args[[5]]
N_ROWS <- as.integer(args[[6]])
N_DRAWS_TARGET <- as.integer(args[[7]])
BATCH_SIZE <- as.integer(args[[8]])
SEED <- as.integer(args[[9]])
R_LIBRARY <- args[[10]]

dir.create(R_LIBRARY, recursive = TRUE, showWarnings = FALSE)
r_minor <- paste(R.version$major, strsplit(R.version$minor, ".", fixed = TRUE)[[1]][1], sep = ".")
user_library <- file.path(Sys.getenv("LOCALAPPDATA"), "R", "win-library", r_minor)
.libPaths(unique(c(
  normalizePath(R_LIBRARY, winslash = "/", mustWork = FALSE),
  normalizePath(user_library, winslash = "/", mustWork = FALSE),
  .libPaths()
)))

suppressPackageStartupMessages({
  library(brms)
  library(posterior)
  library(matrixStats)
})

fit <- readRDS(MODEL_RDS)
fit_data <- fit[["data"]]
numeric_columns <- c("row_index", "pix_row", "pix_col", "lon", "lat", "PGV", "GWTD", "LPI", "Dist2Water")
numeric_values <- readBin(INPUT_BIN, what = numeric(), n = N_ROWS * length(numeric_columns), size = 8L, endian = "little")
if (length(numeric_values) != N_ROWS * length(numeric_columns)) stop("Incomplete QuakeLiq numeric bridge file.")
input <- as.data.frame(matrix(numeric_values, nrow = N_ROWS, ncol = length(numeric_columns), byrow = TRUE))
names(input) <- numeric_columns
lc_codes <- readBin(LC_BIN, what = integer(), n = N_ROWS, size = 4L, endian = "little")
if (length(lc_codes) != N_ROWS) stop("Incomplete QuakeLiq LC100 bridge file.")

lc_levels <- levels(fit_data[["LC100"]])
lc_contrasts <- attr(fit_data[["LC100"]], "contrasts", exact = TRUE)
if (is.null(lc_contrasts)) {
  lc_contrasts <- stats::contr.sum(length(lc_levels))
  rownames(lc_contrasts) <- lc_levels
}
lc_labels <- c("urban", "cropland", "vegetated", "other")
if (any(lc_codes < 1L | lc_codes > length(lc_labels))) stop("LC100 bridge codes must be in 1:4.")
input[["LC100"]] <- lc_labels[lc_codes]
unknown_lc <- setdiff(unique(input[["LC100"]]), lc_levels)
if (length(unknown_lc) > 0L) stop("Unknown LC100 levels: ", paste(unknown_lc, collapse = ", "))

inventory_levels <- levels(fit_data[["inventory_group"]])
complete_levels <- levels(fit_data[["event_complete_id"]])
incomplete_levels <- levels(fit_data[["event_incomplete_id"]])
new_event_id <- "new_complete_quakeliq_event"

input[["inventory_group"]] <- factor("complete", levels = inventory_levels)
input[["LC100"]] <- factor(input[["LC100"]], levels = lc_levels)
contrasts(input[["LC100"]]) <- lc_contrasts
input[["event_complete_id"]] <- factor(new_event_id, levels = unique(c(complete_levels, new_event_id)))
input[["event_incomplete_id"]] <- factor("not_incomplete", levels = incomplete_levels)
input[["complete_event_re"]] <- 1
input[["incomplete_event_re"]] <- 0
input[["case_weight"]] <- 1

draws_df <- posterior::as_draws_df(fit)
n_available <- nrow(draws_df)
n_draws <- min(N_DRAWS_TARGET, n_available)
set.seed(SEED)
draw_ids <- sort(sample.int(n_available, size = n_draws, replace = FALSE))

find_sd_parameter <- function(draw_names) {
  exact <- "sd_event_complete_id__complete_event_re"
  if (exact %in% draw_names) return(exact)
  candidates <- draw_names[grepl("^sd_event_complete_id__", draw_names)]
  preferred <- candidates[grepl("complete_event_re", candidates, fixed = TRUE)]
  if (length(preferred) == 1L) return(preferred[[1]])
  if (length(candidates) == 1L) return(candidates[[1]])
  stop("Cannot identify complete-event SD parameter. Candidates: ", paste(candidates, collapse = ", "))
}

sd_parameter <- find_sd_parameter(names(draws_df))
sd_complete <- as.numeric(draws_df[[sd_parameter]][draw_ids])
set.seed(SEED + 1L)
# One new-event offset is sampled per posterior draw and reused for every map cell.
event_offset <- stats::rnorm(n_draws, mean = 0, sd = sd_complete)

n <- nrow(input)
q025 <- numeric(n)
q50 <- numeric(n)
q975 <- numeric(n)
prob_mean <- numeric(n)

starts <- seq.int(1L, n, by = BATCH_SIZE)
for (batch_index in seq_along(starts)) {
  first <- starts[[batch_index]]
  last <- min(first + BATCH_SIZE - 1L, n)
  index <- first:last
  message(sprintf("QuakeLiq brms batch %d/%d: rows %d-%d", batch_index, length(starts), first, last))
  eta <- brms::posterior_linpred(
    fit,
    newdata = input[index, , drop = FALSE],
    re_formula = NA,
    transform = FALSE,
    draw_ids = draw_ids
  )
  eta <- sweep(as.matrix(eta), 1L, event_offset, "+")
  probability <- plogis(eta)
  quantiles <- matrixStats::colQuantiles(probability, probs = c(0.025, 0.5, 0.975), drop = FALSE)
  q025[index] <- quantiles[, 1]
  q50[index] <- quantiles[, 2]
  q975[index] <- quantiles[, 3]
  prob_mean[index] <- matrixStats::colMeans2(probability)
  rm(eta, probability, quantiles)
  gc(verbose = FALSE)
}

output <- cbind(
  input[["row_index"]], input[["pix_row"]], input[["pix_col"]], input[["lon"]], input[["lat"]],
  prob_mean, q025, q50, q975, q975 - q025
)
connection <- file(OUTPUT_BIN, open = "wb")
writeBin(as.vector(t(output)), connection, size = 8L, endian = "little")
close(connection)

draw_metadata <- data.frame(
  local_draw_index = seq_len(n_draws),
  posterior_draw_id = draw_ids,
  complete_event_sd = sd_complete,
  sampled_event_offset = event_offset
)
write.csv(draw_metadata, DRAW_METADATA, row.names = FALSE)
