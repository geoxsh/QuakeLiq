from __future__ import annotations

import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import scipy.ndimage
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.mask import mask as rasterio_mask
from rasterio.merge import merge as rasterio_merge
from rasterio.transform import rowcol
from rasterio.warp import calculate_default_transform, reproject

from .create_liquefaction_affected_area import GridContext, NODATA, grid_coordinates, sample_raster_at_grid, write_grid_raster
from .define_file_path import QuakeLiqConfig
from .download_PGA_PGV import ShakeMapComponent


DIST_NODATA = -9999.0
SEASONALITY_NODATA = 255
SEASONALITY_URL = "https://storage.googleapis.com/global-surface-water/downloads2021/seasonality"
LC_LABELS = {1: "urban", 2: "cropland", 3: "vegetated", 4: "other"}
MODEL_DIST2WATER_CAP_KM = 10.0


def _report(progress: Callable[[str], None] | None, message: str, started: float | None = None) -> float:
    now = time.perf_counter()
    if progress:
        suffix = "" if started is None else f" ({now - started:.1f} s)"
        progress(message + suffix)
    return now


@dataclass
class PredictorResult:
    table: pd.DataFrame
    feature_paths: dict[str, Path]
    exclusion_counts: dict[str, int]
    lpi_region: str
    gwtd_region: str


def compute_lpi_array(a: np.ndarray, b: np.ndarray, pga_m: np.ndarray) -> np.ndarray:
    # The surrogate model defines LPI as zero below 0.1 g magnitude-scaled PGA.
    with np.errstate(divide="ignore", invalid="ignore"):
        valid = (b != 0) & np.isfinite(a) & np.isfinite(b) & np.isfinite(pga_m)
        out = np.full(a.shape, np.nan, dtype=np.float32)
        out[valid & (pga_m < 0.1)] = 0.0
        active = valid & (pga_m >= 0.1)
        av, bv, pv = a[active], b[active], pga_m[active]
        out[active] = (av * np.arctan(bv * (pv - 0.01 * av / bv) ** 2)).astype(np.float32)
    return out


def combine_component_lpi(component_lpis: list[np.ndarray]) -> np.ndarray:
    if not component_lpis:
        raise ValueError("At least one component LPI array is required.")
    stacked = np.stack(component_lpis)
    valid = np.isfinite(stacked).any(axis=0)
    combined = np.full(stacked.shape[1:], np.nan, dtype=np.float32)
    if valid.any():
        combined[valid] = np.nanmax(stacked[:, valid], axis=0).astype(np.float32)
    return combined


def reclassify_lc100(raw: np.ndarray) -> np.ndarray:
    # Water and invalid classes are excluded; terrestrial classes map to the four model levels.
    values = np.asarray(raw)
    result = np.zeros(values.shape, dtype=np.uint8)
    valid = np.isfinite(values) & ~np.isin(values.astype(np.int32, copy=False), [80, 200, 255])
    result[valid] = 4
    result[valid & (values == 50)] = 1
    result[valid & (values == 40)] = 2
    vegetated = np.isin(values.astype(np.int32, copy=False), [20, 30, 100, *range(111, 117), *range(121, 127)])
    result[valid & vegetated] = 3
    return result


def _source_valid_count(path: Path, bounds_4326) -> int:
    minx, miny, maxx, maxy = bounds_4326
    with rasterio.open(path) as src:
        if src.crs and src.crs.to_epsg() != 4326:
            transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            minx, miny = transformer.transform(minx, miny)
            maxx, maxy = transformer.transform(maxx, maxy)
        rows, cols = rowcol(src.transform, [minx, maxx], [maxy, miny])
        r0, r1 = max(0, min(rows)), min(src.height, max(rows) + 1)
        c0, c1 = max(0, min(cols)), min(src.width, max(cols) + 1)
        if r1 <= r0 or c1 <= c0:
            return 0
        window = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
        data = src.read(1, window=window)
        valid = np.isfinite(data)
        if src.nodata is not None:
            valid &= ~np.isclose(data, src.nodata)
        return int(valid.sum())


def find_lpi_region(domain_gdf: gpd.GeoDataFrame, lpi_dir: Path) -> tuple[str, Path, Path]:
    bounds = domain_gdf.to_crs("EPSG:4326").total_bounds
    candidates = []
    for folder in sorted(lpi_dir.iterdir()):
        if not folder.is_dir():
            continue
        region = folder.name
        a_path = folder / f"LPI_A_{region}.tif"
        b_path = folder / f"LPI_B_{region}.tif"
        if a_path.exists() and b_path.exists():
            count = _source_valid_count(a_path, bounds)
            if count:
                candidates.append((count, region, a_path, b_path))
    if not candidates:
        raise ValueError("No LPI coefficient region overlaps the prediction domain.")
    _, region, a_path, b_path = max(candidates)
    return region, a_path, b_path


def find_gwtd_region(domain_gdf: gpd.GeoDataFrame, gwtd_dir: Path) -> tuple[str, Path]:
    bounds = domain_gdf.to_crs("EPSG:4326").total_bounds
    candidates = []
    for path in sorted(gwtd_dir.glob("*_WTD_annualmean.tif")):
        count = _source_valid_count(path, bounds)
        if count:
            candidates.append((count, path.name.split("_")[0], path))
    if not candidates:
        raise ValueError("No GWTD raster overlaps the prediction domain.")
    _, region, path = max(candidates)
    return region, path


def _clip_raster(path: Path, domain_gdf: gpd.GeoDataFrame, output_path: Path, near_zero=False) -> Path:
    with rasterio.open(path) as src:
        domain = domain_gdf.to_crs(src.crs or "EPSG:4326")
        geoms = [geom.__geo_interface__ for geom in domain.geometry if geom is not None and not geom.is_empty]
        data, transform = rasterio_mask(src, geoms, crop=True, filled=False)
        # Integer source rasters cannot accept NaN as a masked-array fill value.
        values = data.astype(np.float32).filled(np.nan)
        if src.nodata is not None:
            values[np.isclose(values, np.float32(src.nodata))] = np.nan
        meta = src.meta.copy()
    if near_zero:
        values[np.isfinite(values) & (np.abs(values) <= 1e-6)] = 0.0
    out = np.where(np.isfinite(values), values, np.float32(NODATA)).astype(np.float32)
    meta.update(driver="GTiff", dtype="float32", nodata=NODATA, height=out.shape[1], width=out.shape[2], transform=transform, count=1, compress="lzw")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(out)
    return output_path


def _sample_raster_on_template(source_path: Path, template_path: Path) -> np.ndarray:
    with rasterio.open(template_path) as template, rasterio.open(source_path) as source:
        result = np.full((template.height, template.width), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(source, 1),
            destination=result,
            src_transform=source.transform,
            src_crs=source.crs or "EPSG:4326",
            src_nodata=source.nodata,
            dst_transform=template.transform,
            dst_crs=template.crs or "EPSG:4326",
            dst_nodata=np.nan,
            resampling=Resampling.nearest,
        )
    return result


def _read_float(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32)
        if src.nodata is not None:
            data[np.isclose(data, src.nodata)] = np.nan
        data[~np.isfinite(data)] = np.nan
        return data, src.meta.copy()


def prepare_lpi(
    components: list[ShakeMapComponent],
    domain_gdf: gpd.GeoDataFrame,
    config: QuakeLiqConfig,
    native_dir: Path,
    progress: Callable[[str], None] | None = None,
) -> tuple[Path, str, list[dict]]:
    started = _report(progress, "[1/8] LPI: selecting and clipping coefficient rasters")
    region, source_a, source_b = find_lpi_region(domain_gdf, config.lpi_dir)
    a_path = _clip_raster(source_a, domain_gdf, native_dir / "LPI_A.tif")
    b_path = _clip_raster(source_b, domain_gdf, native_dir / "LPI_B.tif")
    a, meta = _read_float(a_path)
    b, _ = _read_float(b_path)
    if a.shape != b.shape:
        raise ValueError("Clipped LPI A/B rasters have different shapes.")
    coefficient_overlap = np.isfinite(a) & np.isfinite(b) & (b != 0)
    if not coefficient_overlap.any():
        raise ValueError(
            f"Selected LPI region '{region}' has no valid overlapping A/B coefficients in the prediction domain."
        )
    component_arrays = []
    component_meta = []
    for component in components:
        component_started = _report(progress, f"      LPI: sampling PGA for {component.event_id}")
        pga = _sample_raster_on_template(component.pga_path, a_path)
        msf = min(6.9 * math.exp(-component.magnitude / 4.0) - 0.058, 1.8)
        if msf <= 0:
            raise ValueError(f"Invalid MSF for {component.event_id}: {msf}")
        lpi = compute_lpi_array(a, b, pga / np.float32(msf))
        component_path = native_dir / f"LPI_{component.event_id}.tif"
        _write_native_float(component_path, lpi, meta)
        component_arrays.append(lpi)
        component_meta.append({"event_id": component.event_id, "magnitude": component.magnitude, "msf": msf, "path": str(component_path)})
        _report(progress, f"      LPI: completed {component.event_id}", component_started)
    combined = combine_component_lpi(component_arrays)
    if not np.isfinite(combined).any():
        raise ValueError(
            f"Event LPI is entirely missing after combining {len(component_arrays)} component(s) in region '{region}'."
        )
    output_path = native_dir / "LPI_max.tif"
    _write_native_float(output_path, combined, meta)
    _report(progress, f"[1/8] LPI complete; region={region}", started)
    return output_path, region, component_meta


def _write_native_float(path: Path, values: np.ndarray, meta: dict) -> Path:
    out = np.where(np.isfinite(values), values, np.float32(NODATA)).astype(np.float32)
    output_meta = meta.copy()
    output_meta.update(driver="GTiff", dtype="float32", nodata=NODATA, height=out.shape[0], width=out.shape[1], count=1, compress="lzw")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **output_meta) as dst:
        dst.write(out, 1)
    return path


def _estimate_metric_crs(gdf: gpd.GeoDataFrame):
    try:
        return gdf.to_crs("EPSG:4326").estimate_utm_crs() or "EPSG:3857"
    except Exception:
        return "EPSG:3857"


def _tile_lon(value: int) -> str:
    return f"{abs(value)}W" if value < 0 else f"{value}E"


def _tile_lat(value: int) -> str:
    return f"{abs(value)}S" if value < 0 else f"{value}N"


def _overlap(bounds, aoi_bounds) -> bool:
    return bounds.left < aoi_bounds[2] and bounds.right > aoi_bounds[0] and bounds.bottom < aoi_bounds[3] and bounds.top > aoi_bounds[1]


def _seasonality_tiles(search_gdf: gpd.GeoDataFrame, cache_dir: Path) -> list[Path]:
    minx, miny, maxx, maxy = search_gdf.to_crs("EPSG:4326").total_bounds
    lon0, lon1 = math.floor(minx / 10) * 10 - 10, math.ceil(maxx / 10) * 10 + 10
    lat0, lat1 = math.floor(miny / 10) * 10 - 10, math.ceil(maxy / 10) * 10 + 10
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for lat in range(lat0, lat1 + 1, 10):
        for lon in range(lon0, lon1 + 1, 10):
            name = f"seasonality_{_tile_lon(lon)}_{_tile_lat(lat)}v1_4_2021.tif"
            path = cache_dir / name
            if not path.exists():
                try:
                    urllib.request.urlretrieve(f"{SEASONALITY_URL}/{name}", path)
                except (urllib.error.HTTPError, urllib.error.URLError):
                    continue
            try:
                with rasterio.open(path) as src:
                    if _overlap(src.bounds, (minx, miny, maxx, maxy)):
                        paths.append(path)
            except rasterio.RasterioError:
                path.unlink(missing_ok=True)
    if not paths:
        raise RuntimeError("No JRC GSW seasonality tiles cover the prediction domain.")
    return paths


def prepare_dist2water(
    domain_gdf: gpd.GeoDataFrame,
    config: QuakeLiqConfig,
    native_dir: Path,
    progress: Callable[[str], None] | None = None,
) -> Path:
    started = _report(progress, "[4/8] Dist2Water: preparing permanent-water raster")
    metric_crs = _estimate_metric_crs(domain_gdf)
    metric_domain = domain_gdf.to_crs(metric_crs)
    geom = metric_domain.geometry.union_all() if hasattr(metric_domain.geometry, "union_all") else metric_domain.geometry.unary_union
    search = gpd.GeoDataFrame(
        geometry=[geom.buffer(config.dist2water_search_km * 1000.0)], crs=metric_crs
    ).to_crs("EPSG:4326")
    tiles = _seasonality_tiles(search, config.seasonality_dir / "tiles")
    _report(progress, f"      Dist2Water: mosaicking {len(tiles)} GSW tile(s)")
    sources = [rasterio.open(path) for path in tiles]
    try:
        mosaic, mosaic_transform = rasterio_merge(sources, nodata=SEASONALITY_NODATA)
        meta = sources[0].meta.copy()
    finally:
        for source in sources:
            source.close()
    meta.update(height=mosaic.shape[1], width=mosaic.shape[2], transform=mosaic_transform, crs="EPSG:4326", nodata=SEASONALITY_NODATA)
    with MemoryFile() as memory:
        with memory.open(**meta) as dataset:
            dataset.write(mosaic)
            clipped, clipped_transform = rasterio_mask(dataset, [g.__geo_interface__ for g in search.geometry], crop=True, nodata=SEASONALITY_NODATA)
            clipped_meta = dataset.meta.copy()
    seasonality = clipped[0]
    clipped_meta.update(height=seasonality.shape[0], width=seasonality.shape[1], transform=clipped_transform, count=1)
    seasonality_path = native_dir / "GSW_seasonality.tif"
    seasonality_meta = clipped_meta.copy()
    seasonality_meta.update(driver="GTiff", dtype="uint8", nodata=SEASONALITY_NODATA, compress="lzw")
    with rasterio.open(seasonality_path, "w", **seasonality_meta) as dst:
        dst.write(seasonality.astype(np.uint8), 1)

    valid = seasonality != SEASONALITY_NODATA
    water = valid & (seasonality >= config.permanent_water_min_months)
    binary = np.where(water, 1.0, np.where(valid, 0.0, DIST_NODATA)).astype(np.float32)
    binary_path = native_dir / "permanent_water_binary.tif"
    binary_meta = clipped_meta.copy()
    binary_meta.update(driver="GTiff", dtype="float32", nodata=DIST_NODATA, compress="lzw")
    with rasterio.open(binary_path, "w", **binary_meta) as dst:
        dst.write(binary, 1)

    bounds = rasterio.transform.array_bounds(binary.shape[0], binary.shape[1], clipped_transform)
    full_metric_transform, full_metric_width, full_metric_height = calculate_default_transform(
        "EPSG:4326", metric_crs, binary.shape[1], binary.shape[0], *bounds
    )
    pixel_margin = 2.0 * max(abs(full_metric_transform.a), abs(full_metric_transform.e))
    compute_bounds = geom.buffer(MODEL_DIST2WATER_CAP_KM * 1000.0 + pixel_margin).bounds
    raw_window = rasterio.windows.from_bounds(*compute_bounds, transform=full_metric_transform)
    col0 = max(0, int(math.floor(raw_window.col_off)))
    row0 = max(0, int(math.floor(raw_window.row_off)))
    col1 = min(full_metric_width, int(math.ceil(raw_window.col_off + raw_window.width)))
    row1 = min(full_metric_height, int(math.ceil(raw_window.row_off + raw_window.height)))
    metric_window = rasterio.windows.Window(col0, row0, col1 - col0, row1 - row0)
    metric_transform = rasterio.windows.transform(metric_window, full_metric_transform)
    metric_width, metric_height = int(metric_window.width), int(metric_window.height)
    metric_binary = np.full((metric_height, metric_width), DIST_NODATA, dtype=np.float32)
    reproject(binary, metric_binary, src_transform=clipped_transform, src_crs="EPSG:4326", src_nodata=DIST_NODATA,
              dst_transform=metric_transform, dst_crs=metric_crs, dst_nodata=DIST_NODATA, resampling=Resampling.nearest)
    metric_valid = metric_binary != DIST_NODATA
    metric_water = metric_binary >= 0.5
    max_m = np.float32(MODEL_DIST2WATER_CAP_KM * 1000.0)
    _report(
        progress,
        f"      Dist2Water: distance transform on {metric_height:,} x {metric_width:,} local cells "
        f"(full 100-km grid would be {full_metric_height:,} x {full_metric_width:,})",
    )
    if metric_water.any():
        distance = scipy.ndimage.distance_transform_edt(~metric_water, sampling=(abs(metric_transform.e), abs(metric_transform.a))).astype(np.float32)
        distance[~metric_valid] = DIST_NODATA
        distance[metric_valid] = np.minimum(distance[metric_valid], max_m)
    else:
        distance = np.where(metric_valid, max_m, DIST_NODATA).astype(np.float32)
    domain_bounds = domain_gdf.to_crs("EPSG:4326").total_bounds
    raw_output_window = rasterio.windows.from_bounds(*domain_bounds, transform=clipped_transform)
    out_col0 = max(0, int(math.floor(raw_output_window.col_off)))
    out_row0 = max(0, int(math.floor(raw_output_window.row_off)))
    out_col1 = min(binary.shape[1], int(math.ceil(raw_output_window.col_off + raw_output_window.width)))
    out_row1 = min(binary.shape[0], int(math.ceil(raw_output_window.row_off + raw_output_window.height)))
    output_window = rasterio.windows.Window(out_col0, out_row0, out_col1 - out_col0, out_row1 - out_row0)
    output_transform = rasterio.windows.transform(output_window, clipped_transform)
    distance_wgs = np.full((int(output_window.height), int(output_window.width)), DIST_NODATA, dtype=np.float32)
    reproject(distance, distance_wgs, src_transform=metric_transform, src_crs=metric_crs, src_nodata=DIST_NODATA,
              dst_transform=output_transform, dst_crs="EPSG:4326", dst_nodata=DIST_NODATA, resampling=Resampling.bilinear)
    distance_path = native_dir / "Dist2Water_raw_m.tif"
    distance_meta = binary_meta.copy()
    distance_meta.update(height=distance_wgs.shape[0], width=distance_wgs.shape[1], transform=output_transform)
    _write_native_float(distance_path, np.where(distance_wgs == DIST_NODATA, np.nan, distance_wgs), distance_meta)
    _report(progress, f"[4/8] Dist2Water complete; searched {config.dist2water_search_km:g} km and capped at {MODEL_DIST2WATER_CAP_KM:g} km", started)
    return distance_path


def prepare_predictors(
    components: list[ShakeMapComponent],
    grid: GridContext,
    config: QuakeLiqConfig,
    feature_dir: Path,
    progress: Callable[[str], None] | None = None,
) -> tuple[PredictorResult, list[dict]]:
    total_started = _report(progress, "Predictor preparation started")
    feature_dir.mkdir(parents=True, exist_ok=True)
    native_dir = feature_dir / "native"
    native_dir.mkdir(parents=True, exist_ok=True)
    domain_gdf = grid.domain_gdf()

    lpi_native, lpi_region, lpi_components = prepare_lpi(components, domain_gdf, config, native_dir, progress)

    started = _report(progress, "[2/8] GWTD: selecting and clipping regional raster")
    gwtd_region, gwtd_source = find_gwtd_region(domain_gdf, config.gwtd_dir)
    gwtd_native = _clip_raster(gwtd_source, domain_gdf, native_dir / "GWTD_raw.tif", near_zero=True)
    _report(progress, f"[2/8] GWTD complete; region={gwtd_region}", started)

    started = _report(progress, "[3/8] LC100: clipping land-cover raster")
    lc100_native = _clip_raster(config.lc100_raster, domain_gdf, native_dir / "LC100_raw.tif")
    _report(progress, "[3/8] LC100 complete", started)

    dist_native = prepare_dist2water(domain_gdf, config, native_dir, progress)

    started = _report(progress, f"[5/8] Aligning four native predictors to {grid.height:,} x {grid.width:,} grid")
    _report(progress, "      Aligning LPI")
    lpi = sample_raster_at_grid(lpi_native, grid)
    _report(progress, "      Aligning GWTD")
    gwtd_raw = sample_raster_at_grid(gwtd_native, grid)
    _report(progress, "      Aligning Dist2Water")
    dist_m = sample_raster_at_grid(dist_native, grid)
    _report(progress, "      Aligning LC100")
    lc100_raw = sample_raster_at_grid(lc100_native, grid)
    _report(progress, "[5/8] Predictor alignment complete", started)

    started = _report(progress, "[6/8] Applying model caps and validity filters")
    lc100_code = reclassify_lc100(lc100_raw)
    # Apply the caps used during model fitting before constructing the prediction table.
    gwtd = np.where(np.isfinite(gwtd_raw), np.maximum(gwtd_raw, -20.0), np.nan).astype(np.float32)
    dist_km = np.where(
        np.isfinite(dist_m), np.clip(dist_m / 1000.0, 0.0, MODEL_DIST2WATER_CAP_KM), np.nan
    ).astype(np.float32)
    pgv = grid.pgv.astype(np.float32)

    finite_predictors = np.isfinite(pgv) & np.isfinite(lpi) & np.isfinite(gwtd) & np.isfinite(dist_km) & (lc100_code > 0)
    valid_mask = grid.domain_mask & finite_predictors
    exclusion_counts = {
        "reference_domain_cells": int(grid.domain_mask.sum()),
        "missing_pgv": int((grid.domain_mask & ~np.isfinite(pgv)).sum()),
        "missing_lpi": int((grid.domain_mask & ~np.isfinite(lpi)).sum()),
        "missing_gwtd": int((grid.domain_mask & ~np.isfinite(gwtd)).sum()),
        "missing_dist2water": int((grid.domain_mask & ~np.isfinite(dist_km)).sum()),
        "excluded_lc100": int((grid.domain_mask & (lc100_code == 0)).sum()),
        "prediction_cells": int(valid_mask.sum()),
    }
    _report(
        progress,
        "      Missing within domain: "
        f"PGV={exclusion_counts['missing_pgv']:,}, "
        f"LPI={exclusion_counts['missing_lpi']:,}, "
        f"GWTD={exclusion_counts['missing_gwtd']:,}, "
        f"Dist2Water={exclusion_counts['missing_dist2water']:,}, "
        f"LC100 excluded={exclusion_counts['excluded_lc100']:,}",
    )
    if not valid_mask.any():
        raise ValueError(
            "No cells remain after predictor validity filtering. "
            f"Per-predictor diagnostics: {exclusion_counts}"
        )
    _report(progress, f"[6/8] Validity filtering complete; retained {int(valid_mask.sum()):,} cells", started)

    started = _report(progress, "[7/8] Writing predictor GeoTIFFs")
    feature_paths = {
        "PGV": write_grid_raster(feature_dir / "PGV.tif", grid, np.where(grid.domain_mask, pgv, np.nan)),
        "LPI": write_grid_raster(feature_dir / "LPI.tif", grid, np.where(grid.domain_mask, lpi, np.nan)),
        "GWTD": write_grid_raster(feature_dir / "GWTD.tif", grid, np.where(grid.domain_mask, gwtd, np.nan)),
        "Dist2Water": write_grid_raster(feature_dir / "Dist2Water.tif", grid, np.where(grid.domain_mask, dist_km, np.nan)),
        "LC100": write_grid_raster(feature_dir / "LC100.tif", grid, np.where(grid.domain_mask, lc100_code, 0), dtype="uint8", nodata=0),
        "domain_mask": write_grid_raster(feature_dir / "prediction_domain_mask.tif", grid, grid.domain_mask.astype(np.uint8), dtype="uint8", nodata=0),
    }
    for event_id, pga in grid.pga_by_event.items():
        feature_paths[f"PGA_{event_id}"] = write_grid_raster(feature_dir / f"PGA_{event_id}.tif", grid, np.where(grid.domain_mask, pga, np.nan))
    _report(progress, "[7/8] Predictor GeoTIFFs complete", started)

    started = _report(progress, "[8/8] Building prediction table")
    rows, cols, lon, lat = grid_coordinates(grid, valid_mask)
    table = pd.DataFrame({
        "row_index": np.arange(1, rows.size + 1, dtype=np.int64),
        "pix_row": rows,
        "pix_col": cols,
        "lon": lon,
        "lat": lat,
        "PGV": pgv[valid_mask],
        "GWTD": gwtd[valid_mask],
        "LPI": lpi[valid_mask],
        "Dist2Water": dist_km[valid_mask],
        "LC100": pd.Categorical([LC_LABELS[int(code)] for code in lc100_code[valid_mask]], categories=list(LC_LABELS.values())),
    })
    _report(progress, f"[8/8] Prediction table complete; {len(table):,} rows", started)
    _report(progress, "Predictor preparation completed", total_started)
    return PredictorResult(table, feature_paths, exclusion_counts, lpi_region, gwtd_region), lpi_components
