from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import FuncFormatter, MaxNLocator


PROBABILITY_BOUNDS = np.array([0, 0.01, 0.025, 0.05, 0.10, 0.20, 0.40, 0.60, 1.00])
INTERVAL_WIDTH_BOUNDS = np.array([0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00])


def _read(path: Path) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32)
        if src.nodata is not None:
            data[np.isclose(data, src.nodata)] = np.nan
        data[(data < 0) | (data > 1)] = np.nan
        extent = (src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top)
    return data, extent


def _discrete_scale(name: str, bounds: np.ndarray, start: float, stop: float):
    colors = plt.get_cmap(name)(np.linspace(start, stop, len(bounds) - 1))
    cmap = ListedColormap(colors)
    cmap.set_bad("#F2F2F2")
    return cmap, BoundaryNorm(bounds, cmap.N, clip=True)


def _format_longitude(value, _):
    return f"{abs(value):.1f}°{'E' if value >= 0 else 'W'}"


def _format_latitude(value, _):
    return f"{abs(value):.1f}°{'N' if value >= 0 else 'S'}"


def make_quicklook(q50_path: Path, width_path: Path, output_path: Path, title: str) -> Path:
    median, extent = _read(q50_path)
    interval_width, width_extent = _read(width_path)
    if not np.allclose(extent, width_extent):
        raise ValueError("Probability and interval-width rasters have different extents.")

    probability_cmap, probability_norm = _discrete_scale(
        "Reds", PROBABILITY_BOUNDS, 0.16, 0.94
    )
    interval_cmap, interval_norm = _discrete_scale(
        "YlGnBu", INTERVAL_WIDTH_BOUNDS, 0.12, 0.94
    )
    panels = [
        (
            median,
            probability_cmap,
            probability_norm,
            PROBABILITY_BOUNDS,
            "Posterior median probability",
        ),
        (
            interval_width,
            interval_cmap,
            interval_norm,
            INTERVAL_WIDTH_BOUNDS,
            "95% credible-interval width",
        ),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.25), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")
    center_latitude = (extent[2] + extent[3]) / 2
    physical_ratio = (extent[1] - extent[0]) * np.cos(np.deg2rad(center_latitude)) / (extent[3] - extent[2])
    longitude_intervals = 2 if physical_ratio < 0.75 else 4

    for panel_index, (ax, panel) in enumerate(zip(axes, panels)):
        values, cmap, norm, bounds, colorbar_label = panel
        image = ax.imshow(
            np.ma.masked_invalid(values),
            extent=extent,
            origin="upper",
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
            aspect="auto",
            rasterized=True,
        )
        ax.set_box_aspect(1 / physical_ratio)
        ax.set_xlabel("Longitude", fontsize=9)
        if panel_index == 0:
            ax.set_ylabel("Latitude", fontsize=9)
        ax.xaxis.set_major_locator(
            MaxNLocator(nbins=longitude_intervals, min_n_ticks=3)
        )
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(FuncFormatter(_format_longitude))
        ax.yaxis.set_major_formatter(FuncFormatter(_format_latitude))
        ax.tick_params(axis="both", labelsize=8, direction="out", length=3, width=0.6)
        for spine in ax.spines.values():
            spine.set_color("#333333")
            spine.set_linewidth(0.65)
        ax.text(
            0.025,
            0.975,
            chr(ord("a") + panel_index),
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
            ha="left",
            va="top",
            color="#111111",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.72,
                "pad": 1.5,
            },
            clip_on=True,
        )
        colorbar = fig.colorbar(
            image,
            ax=ax,
            orientation="horizontal",
            ticks=bounds,
            boundaries=bounds,
            spacing="uniform",
            fraction=0.055,
            pad=0.13,
        )
        colorbar.set_label(colorbar_label, fontsize=8.5, labelpad=5)
        colorbar.ax.tick_params(labelsize=7.5, length=2.5, width=0.55, pad=2)
        colorbar.ax.set_xticklabels([f"{value:g}" for value in bounds])
        colorbar.outline.set_linewidth(0.55)

    fig.suptitle(title, fontsize=12, y=0.98)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.17, top=0.91, wspace=0.18)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path
