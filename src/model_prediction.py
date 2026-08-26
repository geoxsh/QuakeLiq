from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .create_liquefaction_affected_area import GridContext, write_grid_raster
from .define_file_path import QuakeLiqConfig


REQUIRED_R_PACKAGES = ("brms", "posterior", "matrixStats")
BRIDGE_INPUT_COLUMNS = ("row_index", "pix_row", "pix_col", "lon", "lat", "PGV", "GWTD", "LPI", "Dist2Water")
BRIDGE_OUTPUT_COLUMNS = (
    "row_index", "pix_row", "pix_col", "lon", "lat", "probability_mean",
    "probability_q025", "probability_q50", "probability_q975", "interval_width_95",
)


def _r_environment(config: QuakeLiqConfig) -> dict[str, str]:
    env = os.environ.copy()
    env["R_LIBS_USER"] = str(config.r_library)
    return env


def check_r_environment(config: QuakeLiqConfig) -> None:
    if not config.rscript_exe.exists():
        raise FileNotFoundError(f"Rscript not found: {config.rscript_exe}")
    expression = (
        "rv <- paste(R.version$major,strsplit(R.version$minor,'.',fixed=TRUE)[[1]][1],sep='.'); "
        "ul <- file.path(Sys.getenv('LOCALAPPDATA'),'R','win-library',rv); "
        ".libPaths(unique(c(normalizePath(Sys.getenv('R_LIBS_USER'),winslash='/',mustWork=FALSE),"
        "normalizePath(ul,winslash='/',mustWork=FALSE),.libPaths()))); "
        f"p <- c({','.join(repr(p) for p in REQUIRED_R_PACKAGES)}); "
        "missing <- p[!vapply(p, requireNamespace, logical(1), quietly=TRUE)]; "
        "if(length(missing)) {cat(paste(missing, collapse=',')); quit(status=2)}"
    )
    result = subprocess.run(
        [str(config.rscript_exe), "-e", expression],
        capture_output=True,
        text=True,
        env=_r_environment(config),
    )
    if result.returncode:
        missing = result.stdout.strip() or result.stderr.strip()
        raise RuntimeError(
            "QuakeLiq R dependencies are not ready: " + missing + "\n"
            "Run r/setup_packages.R from the setup cell in QuakeLiq.ipynb."
        )


def run_brms_prediction(
    config: QuakeLiqConfig,
    input_parquet: Path,
    output_parquet: Path,
    draw_metadata_csv: Path,
    n_draws: int,
    batch_size: int,
    seed: int,
) -> None:
    check_r_environment(config)
    script = config.root / "r" / "predict_brms.R"
    bridge_root = output_parquet.parent / ".quakeliq_bridge"
    bridge_root.mkdir(parents=True, exist_ok=True)
    input_binary = bridge_root / "prediction_input.bin"
    lc_binary = bridge_root / "prediction_lc100.bin"
    output_binary = bridge_root / "prediction_output.bin"
    input_frame = pd.read_parquet(input_parquet)
    missing = [column for column in (*BRIDGE_INPUT_COLUMNS, "LC100") if column not in input_frame]
    if missing:
        raise KeyError(f"Prediction input is missing bridge columns: {missing}")
    numeric = input_frame.loc[:, BRIDGE_INPUT_COLUMNS].to_numpy(dtype="<f8", copy=True)
    numeric.tofile(input_binary)
    lc_map = {"urban": 1, "cropland": 2, "vegetated": 3, "other": 4}
    lc_codes = input_frame["LC100"].astype(str).map(lc_map)
    if lc_codes.isna().any():
        raise ValueError("Prediction input contains unknown LC100 classes.")
    lc_codes.to_numpy(dtype="<i4").tofile(lc_binary)
    command = [
        str(config.rscript_exe), str(script), str(config.model_rds), str(input_binary), str(lc_binary),
        str(output_binary), str(draw_metadata_csv), str(len(input_frame)), str(n_draws),
        str(batch_size), str(seed), str(config.r_library),
    ]
    try:
        subprocess.run(command, check=True, env=_r_environment(config), cwd=config.root)
        output = np.fromfile(output_binary, dtype="<f8")
        expected = len(input_frame) * len(BRIDGE_OUTPUT_COLUMNS)
        if output.size != expected:
            raise RuntimeError(f"R prediction bridge returned {output.size} values; expected {expected}.")
        frame = pd.DataFrame(output.reshape(len(input_frame), -1), columns=BRIDGE_OUTPUT_COLUMNS)
        frame.to_parquet(output_parquet, index=False)
    finally:
        input_binary.unlink(missing_ok=True)
        lc_binary.unlink(missing_ok=True)
        output_binary.unlink(missing_ok=True)
        try:
            bridge_root.rmdir()
        except OSError:
            pass


def write_probability_rasters(grid: GridContext, quantiles: pd.DataFrame, output_dir: Path) -> dict[str, Path]:
    rows = quantiles["pix_row"].to_numpy(dtype=np.int64)
    cols = quantiles["pix_col"].to_numpy(dtype=np.int64)
    specifications = {
        "q025": ("probability_q025", "liquefaction_probability_q025.tif"),
        "q50": ("probability_q50", "liquefaction_probability_q50.tif"),
        "q975": ("probability_q975", "liquefaction_probability_q975.tif"),
        "interval_width": ("interval_width_95", "liquefaction_probability_95pct_interval_width.tif"),
    }
    paths = {}
    for key, (column, filename) in specifications.items():
        values = np.full(grid.shape, np.nan, dtype=np.float32)
        values[rows, cols] = quantiles[column].to_numpy(dtype=np.float32)
        paths[key] = write_grid_raster(output_dir / filename, grid, values)
    return paths
