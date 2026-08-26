from __future__ import annotations

import json
import shutil
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.warp import reproject
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


USGS_EVENT_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
NODATA = -9999.0


@dataclass(frozen=True)
class ShakeMapComponent:
    event_id: str
    magnitude: float
    event_time_ms: int
    event_title: str
    product_id: str
    product_source: str
    product_update_time: int
    raster_url: str
    pga_path: Path
    pgv_path: Path

    def metadata(self) -> dict:
        out = asdict(self)
        out["pga_path"] = str(self.pga_path)
        out["pgv_path"] = str(self.pgv_path)
        return out


def _session() -> requests.Session:
    retry = Retry(total=4, connect=4, read=4, backoff_factor=0.8, status_forcelist=(429, 500, 502, 503, 504))
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def _rank_product(product: dict) -> tuple[float, int]:
    try:
        weight = float(product.get("preferredWeight", 0))
    except (TypeError, ValueError):
        weight = 0.0
    try:
        update_time = int(product.get("updateTime", 0))
    except (TypeError, ValueError):
        update_time = 0
    return weight, update_time


def select_shakemap_product(event_data: dict) -> dict:
    products = event_data.get("properties", {}).get("products", {}).get("shakemap", [])
    candidates = [p for p in products if str(p.get("status", "")).upper() != "DELETE"]
    if not candidates:
        raise RuntimeError("The USGS event has no usable ShakeMap product.")
    preferred = max(candidates, key=_rank_product)
    preferred_source = preferred.get("source")
    same_source = [p for p in candidates if p.get("source") == preferred_source]
    return max(same_source, key=_rank_product)


def fetch_event_data(event_id: str, session: requests.Session | None = None) -> dict:
    """Fetch one USGS event GeoJSON document."""
    owns_session = session is None
    session = session or _session()
    try:
        response = session.get(
            USGS_EVENT_URL,
            params={"eventid": event_id, "format": "geojson"},
            timeout=45,
        )
        response.raise_for_status()
        return response.json()
    finally:
        if owns_session:
            session.close()


def select_primary_event_id(event_data_by_id: dict[str, dict]) -> str:
    """Select the largest-magnitude event; resolve ties by earliest origin time."""
    if not event_data_by_id:
        raise ValueError("At least one component event ID is required.")
    candidates = []
    for event_id, event_data in event_data_by_id.items():
        properties = event_data.get("properties", {})
        magnitude = properties.get("mag")
        origin_time = properties.get("time")
        if magnitude is None or origin_time is None:
            raise RuntimeError(
                f"USGS metadata for {event_id} lacks magnitude or origin time."
            )
        candidates.append((event_id, float(magnitude), int(origin_time)))
    return max(candidates, key=lambda item: (item[1], -item[2]))[0]


def _raster_zip_item(product: dict) -> dict:
    contents = product.get("contents", {})
    item = contents.get("download/raster.zip")
    if item:
        return item
    for key, value in contents.items():
        if key.lower().endswith("raster.zip") or str(value.get("url", "")).lower().endswith("raster.zip"):
            return value
    raise RuntimeError("The selected ShakeMap has no raster.zip product.")


def _write_exp_raster(flt_path: Path, output_path: Path) -> None:
    with rasterio.open(flt_path) as src:
        raw = src.read(1, masked=True).astype(np.float64)
        values = np.exp(raw.filled(np.nan)).astype(np.float32)
        valid = np.isfinite(values)
        values[~valid] = np.float32(NODATA)
        meta = src.meta.copy()
        meta.update(driver="GTiff", dtype="float32", count=1, nodata=NODATA, compress="lzw", crs=src.crs or "EPSG:4326")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(values, 1)


def prepare_component(
    event_id: str,
    component_dir: Path,
    force_download: bool = False,
    event_data: dict | None = None,
) -> ShakeMapComponent:
    component_dir.mkdir(parents=True, exist_ok=True)
    with _session() as session:
        event_data = event_data or fetch_event_data(event_id, session=session)
        props = event_data["properties"]
        product = select_shakemap_product(event_data)
        raster_item = _raster_zip_item(product)
        update_time = int(product.get("updateTime", 0))
        manifest_path = component_dir / "shakemap_manifest.json"
        pga_path = component_dir / "PGA.tif"
        pgv_path = component_dir / "PGV.tif"

        current = None
        if manifest_path.exists():
            try:
                current = json.loads(manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                current = None
        reusable = (
            not force_download
            and pga_path.exists()
            and pgv_path.exists()
            and current
            and int(current.get("product_update_time", -1)) == update_time
            and current.get("raster_url") == raster_item["url"]
        )

        if not reusable:
            zip_path = component_dir / f"{event_id}_raster.zip"
            with session.get(raster_item["url"], timeout=300, stream=True) as download:
                download.raise_for_status()
                with zip_path.open("wb") as stream:
                    shutil.copyfileobj(download.raw, stream)
            if not zipfile.is_zipfile(zip_path):
                raise RuntimeError(f"Invalid ShakeMap archive downloaded for {event_id}.")
            with zipfile.ZipFile(zip_path) as archive:
                names = set(archive.namelist())
                missing = {"pga_mean.flt", "pgv_mean.flt"} - names
                if missing:
                    raise RuntimeError(f"ShakeMap archive for {event_id} is missing {sorted(missing)}.")
                archive.extractall(component_dir)
            _write_exp_raster(component_dir / "pga_mean.flt", pga_path)
            _write_exp_raster(component_dir / "pgv_mean.flt", pgv_path)

    component = ShakeMapComponent(
        event_id=event_id,
        magnitude=float(props["mag"]),
        event_time_ms=int(props["time"]),
        event_title=str(props.get("title") or props.get("place") or event_id),
        product_id=str(product.get("id") or f"{product.get('source', '')}:{product.get('code', '')}"),
        product_source=str(product.get("source", "")),
        product_update_time=update_time,
        raster_url=str(raster_item["url"]),
        pga_path=pga_path,
        pgv_path=pgv_path,
    )
    manifest = {**component.metadata(), "prepared_unix_time": int(time.time())}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return component


def create_pixelwise_max(input_paths: list[Path], output_path: Path) -> Path:
    if not input_paths:
        raise ValueError("At least one raster is required.")
    with rasterio.open(input_paths[0]) as ref:
        meta = ref.meta.copy()
        ref_arr = ref.read(1).astype(np.float32)
        ref_arr[~np.isfinite(ref_arr)] = np.nan
        if ref.nodata is not None:
            ref_arr[np.isclose(ref_arr, ref.nodata)] = np.nan
        arrays = [ref_arr]
        shape = (ref.height, ref.width)
        transform = ref.transform
        crs = ref.crs
    for path in input_paths[1:]:
        aligned = np.full(shape, np.nan, dtype=np.float32)
        with rasterio.open(path) as src:
            reproject(
                rasterio.band(src, 1), aligned,
                src_transform=src.transform, src_crs=src.crs or "EPSG:4326", src_nodata=src.nodata,
                dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        arrays.append(aligned)
    with np.errstate(all="ignore"):
        result = np.nanmax(np.stack(arrays), axis=0).astype(np.float32)
    result[~np.isfinite(result)] = np.float32(NODATA)
    meta.update(driver="GTiff", dtype="float32", count=1, nodata=NODATA, compress="lzw")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(result, 1)
    return output_path
