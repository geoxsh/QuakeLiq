from __future__ import annotations

import hashlib
import json
import logging
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import pandas as pd

from .create_liquefaction_affected_area import build_prediction_grid
from .define_file_path import QuakeLiqConfig
from .download_PGA_PGV import (
    ShakeMapComponent,
    create_pixelwise_max,
    fetch_event_data,
    prepare_component,
    select_primary_event_id,
)
from .feature_extraction import prepare_predictors
from .model_prediction import run_brms_prediction, write_probability_rasters
from .plot_utils import make_quicklook


PREDICTOR_CACHE_VERSION = 4


@dataclass(frozen=True)
class RunResult:
    run_id: str
    output_dir: Path
    prediction_input: Path
    prediction_quantiles: Path
    probability_rasters: dict[str, Path]
    quicklook: Path
    metadata: Path


def _run_id(primary_event_id: str, component_ids: list[str]) -> str:
    if len(component_ids) == 1:
        return primary_event_id
    other_event_ids = sorted(
        event_id for event_id in component_ids if event_id != primary_event_id
    )
    return "_".join(("composite", primary_event_id, *other_event_ids))


def _sha256(path: Path, chunk_size=1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _predictor_cache_signature(config: QuakeLiqConfig, components: list[ShakeMapComponent], grid) -> tuple[str, dict]:
    static_sources = [config.reference_grid, config.lc100_raster]
    static_sources.extend(sorted(config.lpi_dir.glob("*/*.tif")))
    static_sources.extend(sorted(config.gwtd_dir.glob("*.tif")))
    payload = {
        "version": PREDICTOR_CACHE_VERSION,
        "components": [
            {
                "event_id": component.event_id,
                "magnitude": component.magnitude,
                "product_update_time": component.product_update_time,
                "raster_url": component.raster_url,
            }
            for component in components
        ],
        "domain_mode": config.domain_mode,
        "pga_threshold_g": config.pga_threshold_g,
        "grid": {
            "height": grid.height,
            "width": grid.width,
            "transform": tuple(grid.transform),
            "crs": str(grid.crs),
        },
        "processing": {
            "gwtd_min_m": -20.0,
            "dist2water_model_cap_km": 10.0,
            "permanent_water_min_months": config.permanent_water_min_months,
        },
        "static_sources": [
            {"path": str(path), "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            for path in static_sources if path.exists()
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), payload


def _logger(output_dir: Path) -> logging.Logger:
    logger = logging.getLogger(f"QuakeLiq.{output_dir.name}")
    logger.setLevel(logging.INFO)
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(output_dir / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def _prepare_shakemaps(
    component_ids: list[str],
    shakemap_dir: Path,
    force_download: bool,
    logger: logging.Logger,
    event_data_by_id: dict[str, dict] | None = None,
) -> tuple[list[ShakeMapComponent], Path]:
    components = []
    for event_id in component_ids:
        logger.info("Preparing USGS ShakeMap for %s", event_id)
        component = prepare_component(
            event_id,
            shakemap_dir / "components" / event_id,
            force_download=force_download,
            event_data=(event_data_by_id or {}).get(event_id),
        )
        components.append(component)

    if len(components) == 1:
        pgv_path = shakemap_dir / "PGV.tif"
        pga_path = shakemap_dir / "PGA.tif"
        shutil.copy2(components[0].pgv_path, pgv_path)
        shutil.copy2(components[0].pga_path, pga_path)
    else:
        # A sequence uses the strongest PGV at each pixel; component PGA remains separate for LPI.
        pgv_path = create_pixelwise_max([component.pgv_path for component in components], shakemap_dir / "Composite_PGV.tif")
        logger.info("Composite sequence PGV created; component PGA rasters remain separate.")
    return components, pgv_path


def _run_quakeliq(
    event_id: str | None = None,
    composite_event_ids: Sequence[str] | None = None,
    input_file: str | Path | None = None,
    force_download: bool = False,
    force_predictors: bool = False,
) -> RunResult:
    """Run the complete QuakeLiq workflow for one event or event sequence."""
    component_ids = list(dict.fromkeys(composite_event_ids or []))
    event_data_by_id = None
    if event_id is None:
        if not component_ids:
            raise ValueError("Provide event_id or at least one composite_event_id.")
        event_data_by_id = {
            component_id: fetch_event_data(component_id)
            for component_id in component_ids
        }
        event_id = select_primary_event_id(event_data_by_id)
    if not component_ids:
        component_ids = [event_id]
    elif event_id not in component_ids:
        component_ids.insert(0, event_id)

    config = QuakeLiqConfig.load(input_file)
    config.validate()
    run_id = _run_id(event_id, component_ids)
    output_dir = config.results_dir / run_id
    shakemap_dir = output_dir / "ShakeMap"
    feature_dir = output_dir / "feature_maps"
    output_dir.mkdir(parents=True, exist_ok=True)
    shakemap_dir.mkdir(parents=True, exist_ok=True)
    logger = _logger(output_dir)

    logger.info("QuakeLiq run started: %s", run_id)
    logger.info("Components: %s", ", ".join(component_ids))
    logger.info("Domain mode: %s; PGA threshold: %.3f g", config.domain_mode, config.pga_threshold_g)
    components, pgv_path = _prepare_shakemaps(
        component_ids,
        shakemap_dir,
        force_download,
        logger,
        event_data_by_id=event_data_by_id,
    )

    # PGA defines the domain and LPI loading but is not passed to the fitted HBM.
    logger.info("Building the MERIT 250 m prediction grid")
    grid = build_prediction_grid(
        config.reference_grid,
        {component.event_id: component.pga_path for component in components},
        pgv_path,
        config.pga_threshold_g,
        config.domain_mode,
    )
    logger.info("Reference domain contains %s cells", f"{int(grid.domain_mask.sum()):,}")

    prediction_input = output_dir / "prediction_input.parquet"
    predictor_cache_path = output_dir / "predictor_cache.json"
    cache_signature, cache_payload = _predictor_cache_signature(config, components, grid)
    predictor_info = None
    predictor_cache_hit = False
    if not force_predictors and prediction_input.exists() and predictor_cache_path.exists():
        try:
            cached = json.loads(predictor_cache_path.read_text(encoding="utf-8"))
            cached_features_exist = all(Path(path).exists() for path in cached.get("feature_paths", {}).values())
            if cached.get("signature") == cache_signature and cached_features_exist:
                predictor_info = cached
                input_table = pd.read_parquet(prediction_input)
                predictor_cache_hit = True
                logger.info("Predictor cache hit: reused %s rows from %s", f"{len(input_table):,}", prediction_input)
        except (OSError, ValueError, KeyError):
            predictor_info = None

    if predictor_info is None:
        logger.info("Preparing PGV, LPI, GWTD, Dist2Water, and LC100")
        predictors, lpi_components = prepare_predictors(components, grid, config, feature_dir, progress=logger.info)
        input_table = predictors.table.copy()
        input_table.insert(0, "event_id", run_id)
        input_table.to_parquet(prediction_input, index=False)
        predictor_info = {
            "signature": cache_signature,
            "signature_inputs": cache_payload,
            "lpi_components": lpi_components,
            "lpi_region": predictors.lpi_region,
            "gwtd_region": predictors.gwtd_region,
            "exclusion_counts": predictors.exclusion_counts,
            "feature_paths": {key: str(path) for key, path in predictors.feature_paths.items()},
        }
        predictor_cache_path.write_text(json.dumps(predictor_info, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Prediction table contains %s valid cells", f"{len(input_table):,}")

    r_quantiles = output_dir / "prediction_quantiles_r.parquet"
    draw_metadata = output_dir / "posterior_draw_metadata.csv"
    logger.info("Running brms prediction with %d draws", config.n_draws)
    run_brms_prediction(
        config, prediction_input, r_quantiles, draw_metadata,
        n_draws=config.n_draws, batch_size=config.batch_size, seed=config.seed,
    )

    quantile_only = pd.read_parquet(r_quantiles)
    predictor_columns = ["event_id", "PGV", "GWTD", "LPI", "Dist2Water", "LC100"]
    quantiles = pd.concat(
        [input_table[predictor_columns].reset_index(drop=True), quantile_only.reset_index(drop=True)],
        axis=1,
    )
    prediction_quantiles = output_dir / "prediction_quantiles.parquet"
    quantiles.to_parquet(prediction_quantiles, index=False)
    r_quantiles.unlink(missing_ok=True)

    assessment_dir = output_dir / "assessment_results"
    assessment_dir.mkdir(parents=True, exist_ok=True)
    probability_rasters = write_probability_rasters(grid, quantiles, assessment_dir)
    quicklook = make_quicklook(
        probability_rasters["q50"], probability_rasters["interval_width"],
        assessment_dir / "prediction_quicklook.png", components[0].event_title,
    )

    metadata = {
        "run_id": run_id,
        "primary_event_id": event_id,
        "component_event_ids": component_ids,
        "components": [component.metadata() for component in components],
        "sequence_processing": {
            "pga": "kept separately by component; threshold domain is the component-wise union",
            "pgv": "pixelwise maximum after Part2-style alignment",
            "lpi": "computed from each component's PGA and Mw, then pixelwise maximum",
            "lpi_components": predictor_info["lpi_components"],
        },
        "domain_mode": config.domain_mode,
        "pga_threshold_g": config.pga_threshold_g,
        "reference_grid": str(config.reference_grid),
        "predictor_units": {"PGV": "cm/s", "LPI": "dimensionless", "GWTD": "m", "Dist2Water": "km", "LC100": "four classes"},
        "predictor_processing": {"GWTD_min_m": -20.0, "Dist2Water_max_km": 10.0, "lpi_region": predictor_info["lpi_region"], "gwtd_region": predictor_info["gwtd_region"], "cache_hit": predictor_cache_hit},
        "exclusion_counts": predictor_info["exclusion_counts"],
        "model": {"path": str(config.model_rds), "sha256": _sha256(config.model_rds)},
        "posterior": {
            "n_draws": config.n_draws,
            "seed": config.seed,
            "batch_size": config.batch_size,
            "inventory_group": "complete",
            "new_event_effect": "one Normal(0, complete-event SD) offset per posterior draw, shared by all map cells",
        },
        "outputs": {key: str(path) for key, path in probability_rasters.items()},
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path = output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("QuakeLiq completed: %s", output_dir)
    return RunResult(run_id, output_dir, prediction_input, prediction_quantiles, probability_rasters, quicklook, metadata_path)


def run_quakeliq(
    event_id: str | None = None,
    composite_event_ids: Sequence[str] | None = None,
    input_file: str | Path | None = None,
    force_download: bool = False,
    force_predictors: bool = False,
) -> RunResult:
    """Run QuakeLiq for one event or a sequence and log complete tracebacks."""
    try:
        return _run_quakeliq(
            event_id=event_id,
            composite_event_ids=composite_event_ids,
            input_file=input_file,
            force_download=force_download,
            force_predictors=force_predictors,
        )
    except Exception:
        component_ids = list(dict.fromkeys(composite_event_ids or ([] if event_id is None else [event_id])))
        if event_id is None and component_ids:
            event_id = component_ids[0]
        if event_id is not None and event_id not in component_ids:
            component_ids.insert(0, event_id)
        try:
            config = QuakeLiqConfig.load(input_file)
            fallback_event_id = event_id or "unknown_event"
            output_dir = config.results_dir / _run_id(fallback_event_id, component_ids or [fallback_event_id])
            output_dir.mkdir(parents=True, exist_ok=True)
            _logger(output_dir).exception("QuakeLiq failed")
        except Exception:
            logging.getLogger("QuakeLiq").exception("QuakeLiq failed before its run log could be prepared")
        raise
