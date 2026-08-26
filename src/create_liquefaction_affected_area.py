from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import array_bounds, xy
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from shapely.geometry import box


NODATA = -9999.0


@dataclass
class GridContext:
    height: int
    width: int
    transform: rasterio.Affine
    crs: rasterio.crs.CRS
    domain_mask: np.ndarray
    pga_by_event: dict[str, np.ndarray]
    pgv: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    def domain_gdf(self) -> gpd.GeoDataFrame:
        west, south, east, north = array_bounds(self.height, self.width, self.transform)
        return gpd.GeoDataFrame(geometry=[box(west, south, east, north)], crs=self.crs)


def _finite(data: np.ndarray, nodata: float | None) -> np.ndarray:
    valid = np.isfinite(data)
    if nodata is not None:
        valid &= ~np.isclose(data, nodata)
    return valid


def _union_bounds_in_reference(paths: list[Path], reference_crs) -> tuple[float, float, float, float]:
    bounds = []
    for path in paths:
        with rasterio.open(path) as src:
            src_crs = src.crs or "EPSG:4326"
            bounds.append(transform_bounds(src_crs, reference_crs, *src.bounds, densify_pts=21))
    return (
        min(value[0] for value in bounds),
        min(value[1] for value in bounds),
        max(value[2] for value in bounds),
        max(value[3] for value in bounds),
    )


def _clamped_window(reference, bounds) -> Window:
    raw = from_bounds(*bounds, transform=reference.transform).round_offsets().round_lengths()
    col0 = max(0, int(raw.col_off))
    row0 = max(0, int(raw.row_off))
    col1 = min(reference.width, int(raw.col_off + raw.width))
    row1 = min(reference.height, int(raw.row_off + raw.height))
    if col1 <= col0 or row1 <= row0:
        raise ValueError("ShakeMap bounds do not overlap the global reference grid.")
    return Window(col0, row0, col1 - col0, row1 - row0)


def reproject_to_grid(
    path: Path,
    shape: tuple[int, int],
    transform,
    crs,
    resampling: Resampling = Resampling.bilinear,
) -> np.ndarray:
    destination = np.full(shape, np.nan, dtype=np.float32)
    with rasterio.open(path) as src:
        reproject(
            rasterio.band(src, 1), destination,
            src_transform=src.transform,
            src_crs=src.crs or "EPSG:4326",
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=crs,
            dst_nodata=np.nan,
            resampling=resampling,
        )
    return destination


def build_prediction_grid(
    reference_path: Path,
    pga_paths: dict[str, Path],
    pgv_path: Path,
    threshold_g: float,
    domain_mode: str,
) -> GridContext:
    if domain_mode not in {"rectangle", "threshold"}:
        raise ValueError("domain_mode must be 'rectangle' or 'threshold'.")
    with rasterio.open(reference_path) as reference:
        ref_crs = reference.crs
        bounds = _union_bounds_in_reference(list(pga_paths.values()), ref_crs)
        initial_window = _clamped_window(reference, bounds)
        ref_values = reference.read(1, window=initial_window).astype(np.float32)
        ref_valid = _finite(ref_values, reference.nodata)
        initial_transform = reference.window_transform(initial_window)

    initial_shape = ref_values.shape
    pga_initial = {
        event_id: reproject_to_grid(path, initial_shape, initial_transform, ref_crs, Resampling.bilinear)
        for event_id, path in pga_paths.items()
    }
    threshold_union = np.zeros(initial_shape, dtype=bool)
    for values in pga_initial.values():
        threshold_union |= np.isfinite(values) & (values >= np.float32(threshold_g))
    threshold_union &= ref_valid
    rows, cols = np.where(threshold_union)
    if rows.size == 0:
        raise ValueError(f"No valid reference cells satisfy PGA >= {threshold_g:g} g.")

    row0, row1 = int(rows.min()), int(rows.max()) + 1
    col0, col1 = int(cols.min()), int(cols.max()) + 1
    crop_window = Window(col0, row0, col1 - col0, row1 - row0)
    crop_transform = rasterio.windows.transform(crop_window, initial_transform)
    slices = np.s_[row0:row1, col0:col1]
    ref_valid = ref_valid[slices]
    threshold_union = threshold_union[slices]
    pga_by_event = {event_id: values[slices] for event_id, values in pga_initial.items()}
    shape = ref_valid.shape
    pgv = reproject_to_grid(pgv_path, shape, crop_transform, ref_crs, Resampling.bilinear)
    # Both modes share the threshold bounding box; threshold additionally masks low-PGA cells.
    domain_mask = ref_valid if domain_mode == "rectangle" else (ref_valid & threshold_union)

    return GridContext(
        height=shape[0],
        width=shape[1],
        transform=crop_transform,
        crs=ref_crs,
        domain_mask=domain_mask,
        pga_by_event=pga_by_event,
        pgv=pgv,
    )


def grid_coordinates(grid: GridContext, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows, cols = np.where(mask)
    xs, ys = xy(grid.transform, rows, cols, offset="center")
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    if grid.crs.to_epsg() != 4326:
        transformer = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
        xs, ys = transformer.transform(xs, ys)
    return rows.astype(np.int32), cols.astype(np.int32), np.asarray(xs), np.asarray(ys)


def sample_raster_at_grid(
    path: Path,
    grid: GridContext,
    mask: np.ndarray | None = None,
    resampling: Resampling = Resampling.nearest,
) -> np.ndarray:
    target_mask = grid.domain_mask if mask is None else mask
    result = reproject_to_grid(path, grid.shape, grid.transform, grid.crs, resampling)
    result[~target_mask] = np.nan
    return result


def write_grid_raster(path: Path, grid: GridContext, values: np.ndarray, dtype="float32", nodata=NODATA) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(values).copy()
    if np.issubdtype(np.dtype(dtype), np.floating):
        data = data.astype(dtype)
        data[~np.isfinite(data)] = np.array(nodata, dtype=dtype)
    else:
        data = data.astype(dtype)
    meta = {
        "driver": "GTiff",
        "height": grid.height,
        "width": grid.width,
        "count": 1,
        "dtype": dtype,
        "crs": grid.crs,
        "transform": grid.transform,
        "nodata": nodata,
        "compress": "lzw",
        "tiled": True,
    }
    with rasterio.open(path, "w", **meta) as dst:
        dst.write(data, 1)
        if min(grid.height, grid.width) >= 256:
            dst.build_overviews([2, 4, 8, 16], Resampling.nearest)
            dst.update_tags(ns="rio_overview", resampling="nearest")
    return path
