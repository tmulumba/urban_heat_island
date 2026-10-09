#!/usr/bin/env python3
"""Conditional no-physical-spillover operator-envelope audit.

The exact Landsat/GEE/ArcGIS resampling chain used to construct the submitted monthly
layers is not recoverable.  This script therefore does *not* claim to reproduce that
chain or calculate a formal upper bound.  It asks a narrower question: under six
transparent native-support/interpolation scenarios, how much apparent signal can a
strictly source-local temperature change place in the final-grid Chebyshev rings?

Documented inputs
-----------------
* Landsat 8 Collection 2 Level-2 ST_B10 was the LST basis.
* TIRS thermal information is natively sampled at approximately 100 m and ST_B10 is
  distributed on a nominal 30 m grid.
* A representative July 2016 final LST GeoTIFF was audited before release. Its
  dimensions, affine, EPSG code, and archive checksum are stored in a compact JSON
  file so the full raster need not be redistributed solely for its metadata.

Explicit scenario assumptions
-----------------------------
* A physical cooling change is confined to one final-grid pixel; all other physical
  pixels are unchanged (the no-physical-spillover null).
* Native thermal support is either a normalized 100 m square average or a normalized
  Gaussian with 100 m full width at half maximum.
* The native 100 m lattice is locally aligned with the final-grid axes.  Its unknown
  x/y phase is swept over a uniform midpoint grid spanning one native cell.
* One nearest-neighbor, bilinear, or Keys bicubic (a=-0.5) interpolation stage maps
  native samples to final-grid pixel centers.

Two scales are reported.  ``literal_c`` injects the preferred sustained-run
direct-trajectory average as
the physical source-pixel change and retains the resulting source attenuation.
``source_anchored_c`` rescales each scenario/phase so that the delivered source pixel
equals the preferred sustained-run direct-trajectory average; this is a scale-free
source-normalized sensitivity, not a claim about the true subpixel temperature change.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[1] / "reports" / "cache" / "matplotlib"),
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from pyproj import Geod
from scipy.special import ndtr

from revision_paths import (
    REPO_DIR,
    REVISION_REPORT_DIR,
    SUBMISSION_GENERATED_DIR,
)


FIGS_DIR = REPO_DIR / "reports" / "Figs"
GRID_METADATA = REPO_DIR / "data" / "provenance" / "operator_grid_metadata.json"
DIRECT_RESULTS = REVISION_REPORT_DIR / "wp4_three_estimands.csv"
WP7_REPORT = REVISION_REPORT_DIR / "wp7_untreated_neighbor_audit.json"

NATIVE_SPACING_M = 100.0
GAUSSIAN_FWHM_M = 100.0
GAUSSIAN_SIGMA_M = GAUSSIAN_FWHM_M / (2.0 * math.sqrt(2.0 * math.log(2.0)))
RINGS = tuple(range(1, 9))
BANDS = {
    "Near (R1--R3)": (1, 2, 3),
    "Middle (R4--R5)": (4, 5),
    "Far (R6--R8)": (6, 7, 8),
}
SUPPORTS = ("square_100m", "gaussian_fwhm_100m")
RESAMPLERS = ("nearest", "bilinear", "bicubic_keys_a-0.5")
SUPPORT_LABELS = {
    "square_100m": "100 m square",
    "gaussian_fwhm_100m": "100 m-FWHM Gaussian",
}
RESAMPLER_LABELS = {
    "nearest": "nearest",
    "bilinear": "bilinear",
    "bicubic_keys_a-0.5": "bicubic",
}
QUANTILES = (0.05, 0.50, 0.95)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the conditional WP6 native-support/resampling operator envelope"
    )
    parser.add_argument(
        "--phases-per-axis",
        type=int,
        default=41,
        help="Midpoint phase locations per native-cell axis (default: 41; 1,681 phases)",
    )
    parser.add_argument(
        "--direct-effect-c",
        type=float,
        default=None,
        help="Override the preferred sustained-run k=0..24 average read from the WP4 audit",
    )
    return parser.parse_args()


def ensure_dirs() -> None:
    for path in (FIGS_DIR, REVISION_REPORT_DIR, SUBMISSION_GENERATED_DIR):
        path.mkdir(parents=True, exist_ok=True)


def read_grid_metadata(path: Path) -> dict[str, Any]:
    """Load the audited representative final-grid geometry."""
    metadata = json.loads(path.read_text())
    required = {
        "width_pixels",
        "height_pixels",
        "crs",
        "model_pixel_scale",
        "model_tiepoint",
        "affine_gdal",
        "representative_pixel",
        "lower_right_outer_corner",
    }
    missing = required - metadata.keys()
    if missing:
        raise ValueError(f"Grid metadata is missing required fields: {sorted(missing)}")
    return {
        "source_metadata": str(path.relative_to(REPO_DIR)),
        "source_file": metadata.get("source_file"),
        "source_archive_sha256": metadata.get("source_archive_sha256"),
        "uncompressed_bytes": metadata.get("uncompressed_bytes"),
        "bigtiff_version": metadata.get("bigtiff_version"),
        "width": int(metadata["width_pixels"]),
        "height": int(metadata["height_pixels"]),
        "epsg": int(str(metadata["crs"]).split(":")[-1]),
        "model_pixel_scale": metadata["model_pixel_scale"],
        "model_tiepoint": metadata["model_tiepoint"],
        "affine_gdal": metadata["affine_gdal"],
        "representative_pixel": metadata["representative_pixel"],
        "lower_right_outer_corner": metadata["lower_right_outer_corner"],
    }


def _decode_tiff_values(
    stream: Any,
    endian: str,
    field_type: int,
    count: int,
    inline_or_offset: bytes,
) -> tuple[Any, ...]:
    formats = {
        1: ("B", 1),
        2: ("c", 1),
        3: ("H", 2),
        4: ("I", 4),
        5: ("II", 8),
        11: ("f", 4),
        12: ("d", 8),
        16: ("Q", 8),
        17: ("q", 8),
        18: ("QQ", 16),
    }
    if field_type not in formats:
        return tuple()
    fmt, width = formats[field_type]
    total = width * count
    if total <= 8:
        raw = inline_or_offset[:total]
    else:
        offset = struct.unpack(endian + "Q", inline_or_offset)[0]
        current = stream.tell()
        stream.seek(offset)
        raw = stream.read(total)
        stream.seek(current)
    if field_type == 2:
        return (raw.decode("ascii", errors="replace").rstrip("\x00"),)
    if field_type in (5, 18):
        unit = fmt
        values = struct.unpack(endian + unit * count, raw)
        return tuple(values)
    return tuple(struct.unpack(endian + fmt * count, raw))


def read_bigtiff_georeferencing(zip_path: Path, member: str) -> dict[str, Any]:
    """Read only the BigTIFF IFD tags needed for dimensions and affine metadata."""
    with zipfile.ZipFile(zip_path) as archive:
        info = archive.getinfo(member)
        with archive.open(info) as stream:
            header = stream.read(16)
            byte_order = header[:2]
            if byte_order == b"II":
                endian = "<"
            elif byte_order == b"MM":
                endian = ">"
            else:
                raise ValueError("Unrecognized TIFF byte order")
            version = struct.unpack(endian + "H", header[2:4])[0]
            if version != 43:
                raise ValueError(f"Expected BigTIFF version 43; received {version}")
            offset_size = struct.unpack(endian + "H", header[4:6])[0]
            if offset_size != 8:
                raise ValueError(f"Expected 8-byte BigTIFF offsets; received {offset_size}")
            ifd_offset = struct.unpack(endian + "Q", header[8:16])[0]
            stream.seek(ifd_offset)
            entry_count = struct.unpack(endian + "Q", stream.read(8))[0]
            entries = [stream.read(20) for _ in range(entry_count)]
            tags: dict[int, tuple[Any, ...]] = {}
            for entry in entries:
                tag, field_type = struct.unpack(endian + "HH", entry[:4])
                count = struct.unpack(endian + "Q", entry[4:12])[0]
                tags[tag] = _decode_tiff_values(
                    stream, endian, field_type, count, entry[12:20]
                )

    width = int(tags[256][0])
    height = int(tags[257][0])
    pixel_scale = [float(v) for v in tags[33550]]
    tiepoint = [float(v) for v in tags[33922]]
    geokeys = [int(v) for v in tags[34735]]
    epsg = None
    for offset in range(4, len(geokeys), 4):
        key_id, location, count, value_offset = geokeys[offset : offset + 4]
        if key_id == 2048 and location == 0 and count == 1:
            epsg = value_offset
            break

    x_origin = tiepoint[3] - tiepoint[0] * pixel_scale[0]
    y_origin = tiepoint[4] + tiepoint[1] * pixel_scale[1]
    center_col = width // 2
    center_row = height // 2
    center_lon = x_origin + (center_col + 0.5) * pixel_scale[0]
    center_lat = y_origin - (center_row + 0.5) * pixel_scale[1]
    geod = Geod(ellps="WGS84")
    _, _, dx_m = geod.inv(
        center_lon - pixel_scale[0] / 2.0,
        center_lat,
        center_lon + pixel_scale[0] / 2.0,
        center_lat,
    )
    _, _, dy_m = geod.inv(
        center_lon,
        center_lat - pixel_scale[1] / 2.0,
        center_lon,
        center_lat + pixel_scale[1] / 2.0,
    )
    return {
        "source_zip": str(zip_path),
        "member": member,
        "uncompressed_bytes": int(info.file_size),
        "bigtiff_version": version,
        "width": width,
        "height": height,
        "epsg": epsg,
        "model_pixel_scale": pixel_scale,
        "model_tiepoint": tiepoint,
        "affine_gdal": [
            x_origin,
            pixel_scale[0],
            0.0,
            y_origin,
            0.0,
            -pixel_scale[1],
        ],
        "representative_pixel": {
            "row": center_row,
            "column": center_col,
            "longitude": center_lon,
            "latitude": center_lat,
            "east_west_width_m": float(dx_m),
            "north_south_height_m": float(dy_m),
        },
        "lower_right_outer_corner": [
            x_origin + width * pixel_scale[0],
            y_origin - height * pixel_scale[1],
        ],
    }


def read_direct_effect(override: float | None) -> tuple[float, str]:
    if override is not None:
        return float(override), "command-line override"
    table = pd.read_csv(DIRECT_RESULTS)
    selected = table.loc[table["key"] == "sustained_primary"]
    if len(selected) != 1:
        raise RuntimeError("Could not uniquely identify sustained_primary in WP4 results")
    value = float(selected.iloc[0]["average_k0_k24"])
    return value, str(DIRECT_RESULTS)


def read_wp7_comparators() -> dict[str, float] | None:
    if not WP7_REPORT.exists():
        return None
    report = json.loads(WP7_REPORT.read_text())
    by_name = {row["name"]: row for row in report.get("variants", [])}
    wanted = {
        "preferred_fixed_cem3_min50": "trailing_fixed_cem3_min50",
        "strict_same_month_excluded_cem3_min25": "trailing_fixed_cem3_strict_min25",
    }
    output: dict[str, float] = {}
    for label, name in wanted.items():
        if name not in by_name:
            continue
        output[label] = float(by_name[name]["post_average"]["spatial_4000m"]["estimate"])
    return output or None


def cubic_kernel(distance_in_cells: np.ndarray, a: float = -0.5) -> np.ndarray:
    x = np.abs(distance_in_cells)
    out = np.zeros_like(x, dtype=float)
    inner = x <= 1.0
    outer = (x > 1.0) & (x < 2.0)
    out[inner] = (
        (a + 2.0) * x[inner] ** 3
        - (a + 3.0) * x[inner] ** 2
        + 1.0
    )
    out[outer] = (
        a * x[outer] ** 3
        - 5.0 * a * x[outer] ** 2
        + 8.0 * a * x[outer]
        - 4.0 * a
    )
    return out


def interpolation_matrix(
    targets_m: np.ndarray,
    native_centers_m: np.ndarray,
    method: str,
) -> np.ndarray:
    distance_cells = (targets_m[:, None] - native_centers_m[None, :]) / NATIVE_SPACING_M
    if method == "nearest":
        matrix = np.zeros_like(distance_cells)
        indices = np.argmin(np.abs(distance_cells), axis=1)
        matrix[np.arange(targets_m.size), indices] = 1.0
        return matrix
    if method == "bilinear":
        return np.maximum(1.0 - np.abs(distance_cells), 0.0)
    if method == "bicubic_keys_a-0.5":
        return cubic_kernel(distance_cells, a=-0.5)
    raise ValueError(f"Unknown interpolation method: {method}")


def square_support_fraction(native_centers_m: np.ndarray, pixel_width_m: float) -> np.ndarray:
    pixel_low = -pixel_width_m / 2.0
    pixel_high = pixel_width_m / 2.0
    support_low = native_centers_m - NATIVE_SPACING_M / 2.0
    support_high = native_centers_m + NATIVE_SPACING_M / 2.0
    overlap = np.maximum(
        0.0,
        np.minimum(support_high, pixel_high) - np.maximum(support_low, pixel_low),
    )
    return overlap / NATIVE_SPACING_M


def gaussian_support_fraction(native_centers_m: np.ndarray, pixel_width_m: float) -> np.ndarray:
    pixel_low = -pixel_width_m / 2.0
    pixel_high = pixel_width_m / 2.0
    return ndtr((pixel_high - native_centers_m) / GAUSSIAN_SIGMA_M) - ndtr(
        (pixel_low - native_centers_m) / GAUSSIAN_SIGMA_M
    )


def native_field(
    support: str,
    x_centers_m: np.ndarray,
    y_centers_m: np.ndarray,
    dx_m: float,
    dy_m: float,
    direct_effect_c: float,
) -> np.ndarray:
    if support == "square_100m":
        x_fraction = square_support_fraction(x_centers_m, dx_m)
        y_fraction = square_support_fraction(y_centers_m, dy_m)
    elif support == "gaussian_fwhm_100m":
        x_fraction = gaussian_support_fraction(x_centers_m, dx_m)
        y_fraction = gaussian_support_fraction(y_centers_m, dy_m)
    else:
        raise ValueError(f"Unknown native support model: {support}")
    return direct_effect_c * y_fraction[:, None] * x_fraction[None, :]


def simulate_grid(
    support: str,
    resampler: str,
    phase_x_m: float,
    phase_y_m: float,
    dx_m: float,
    dy_m: float,
    direct_effect_c: float,
) -> tuple[np.ndarray, dict[str, float]]:
    fine_index = np.arange(-max(RINGS), max(RINGS) + 1)
    x_targets = fine_index * dx_m
    y_targets = fine_index * dy_m
    native_index = np.arange(-8, 9)
    x_native = phase_x_m + native_index * NATIVE_SPACING_M
    y_native = phase_y_m + native_index * NATIVE_SPACING_M
    wx = interpolation_matrix(x_targets, x_native, resampler)
    wy = interpolation_matrix(y_targets, y_native, resampler)
    native = native_field(
        support, x_native, y_native, dx_m, dy_m, direct_effect_c
    )
    delivered = wy @ native @ wx.T
    diagnostics = {
        "x_weight_sum_error": float(np.max(np.abs(wx.sum(axis=1) - 1.0))),
        "y_weight_sum_error": float(np.max(np.abs(wy.sum(axis=1) - 1.0))),
        "native_sum": float(np.sum(native)),
    }
    return delivered, diagnostics


def cell_masks() -> tuple[dict[int, np.ndarray], dict[str, np.ndarray]]:
    radius = max(RINGS)
    rows, cols = np.indices((2 * radius + 1, 2 * radius + 1))
    chebyshev = np.maximum(np.abs(rows - radius), np.abs(cols - radius))
    ring_masks = {ring: chebyshev == ring for ring in RINGS}
    band_masks = {
        name: np.isin(chebyshev, np.asarray(rings, dtype=int))
        for name, rings in BANDS.items()
    }
    return ring_masks, band_masks


def run_phase_sweep(
    metadata: dict[str, Any],
    direct_effect_c: float,
    phases_per_axis: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if phases_per_axis < 3:
        raise ValueError("--phases-per-axis must be at least 3")
    representative = metadata["representative_pixel"]
    dx_m = float(representative["east_west_width_m"])
    dy_m = float(representative["north_south_height_m"])
    phase_values = (
        (np.arange(phases_per_axis, dtype=float) + 0.5)
        * NATIVE_SPACING_M
        / phases_per_axis
        - NATIVE_SPACING_M / 2.0
    )
    ring_masks, band_masks = cell_masks()
    rows: list[dict[str, Any]] = []
    max_weight_error = 0.0
    square_mass_errors: list[float] = []
    source_values: list[float] = []

    for support in SUPPORTS:
        for resampler in RESAMPLERS:
            for phase_x_m in phase_values:
                for phase_y_m in phase_values:
                    grid, diagnostics = simulate_grid(
                        support,
                        resampler,
                        float(phase_x_m),
                        float(phase_y_m),
                        dx_m,
                        dy_m,
                        direct_effect_c,
                    )
                    max_weight_error = max(
                        max_weight_error,
                        diagnostics["x_weight_sum_error"],
                        diagnostics["y_weight_sum_error"],
                    )
                    if support == "square_100m":
                        expected_native_sum = (
                            direct_effect_c * dx_m * dy_m / NATIVE_SPACING_M**2
                        )
                        square_mass_errors.append(
                            abs(diagnostics["native_sum"] - expected_native_sum)
                            / abs(expected_native_sum)
                        )

                    center = max(RINGS)
                    source = float(grid[center, center])
                    if abs(source) < 1e-12:
                        raise RuntimeError(
                            f"Near-zero delivered source for {support}/{resampler}/"
                            f"phase=({phase_x_m},{phase_y_m})"
                        )
                    source_values.append(source)
                    row: dict[str, Any] = {
                        "support_model": support,
                        "resampler": resampler,
                        "phase_x_m": float(phase_x_m),
                        "phase_y_m": float(phase_y_m),
                        "source_literal_c": source,
                        "source_ratio": 1.0,
                        "source_anchored_c": direct_effect_c,
                    }
                    for ring, mask in ring_masks.items():
                        literal = float(np.mean(grid[mask]))
                        ratio = literal / source
                        row[f"ring{ring}_literal_c"] = literal
                        row[f"ring{ring}_source_ratio"] = ratio
                        row[f"ring{ring}_source_anchored_c"] = direct_effect_c * ratio
                    for band, mask in band_masks.items():
                        key = band.split()[0].lower()
                        literal = float(np.mean(grid[mask]))
                        ratio = literal / source
                        row[f"{key}_literal_c"] = literal
                        row[f"{key}_source_ratio"] = ratio
                        row[f"{key}_source_anchored_c"] = direct_effect_c * ratio
                    rows.append(row)

    phase_frame = pd.DataFrame(rows)
    phase_lookup = {
        round(float(value), 12): index for index, value in enumerate(phase_values)
    }
    symmetry_errors: list[float] = []
    for _, scenario in phase_frame.groupby(["support_model", "resampler"], sort=False):
        indexed = scenario.set_index(
            [scenario["phase_x_m"].round(12), scenario["phase_y_m"].round(12)]
        )
        for phase_x_m in phase_values:
            for phase_y_m in phase_values:
                if round(float(-phase_x_m), 12) not in phase_lookup:
                    continue
                key_a = (round(float(phase_x_m), 12), round(float(phase_y_m), 12))
                key_b = (round(float(-phase_x_m), 12), round(float(-phase_y_m), 12))
                a = indexed.loc[key_a]
                b = indexed.loc[key_b]
                for ring in RINGS:
                    symmetry_errors.append(
                        abs(float(a[f"ring{ring}_literal_c"]) - float(b[f"ring{ring}_literal_c"]))
                    )

    counts_ok = {
        f"ring{ring}": int(np.count_nonzero(mask)) == 8 * ring
        for ring, mask in ring_masks.items()
    }
    native_nodes = np.arange(-4, 5, dtype=float) * NATIVE_SPACING_M
    node_reproduction_errors = {
        method: float(
            np.max(
                np.abs(
                    interpolation_matrix(native_nodes, native_nodes, method)
                    - np.eye(native_nodes.size)
                )
            )
        )
        for method in RESAMPLERS
    }
    linearity_errors: dict[str, float] = {}
    for support in SUPPORTS:
        for resampler in RESAMPLERS:
            once, _ = simulate_grid(
                support, resampler, 0.0, 0.0, dx_m, dy_m, direct_effect_c
            )
            twice, _ = simulate_grid(
                support, resampler, 0.0, 0.0, dx_m, dy_m, 2.0 * direct_effect_c
            )
            linearity_errors[f"{support}__{resampler}"] = float(
                np.max(np.abs(twice - 2.0 * once))
            )
    validation = {
        "phase_values_m": [float(v) for v in phase_values],
        "phases_per_axis": phases_per_axis,
        "phase_combinations_per_scenario": phases_per_axis**2,
        "scenario_count": len(SUPPORTS) * len(RESAMPLERS),
        "maximum_interpolation_partition_of_unity_error": max_weight_error,
        "maximum_square_support_mass_relative_error": float(max(square_mass_errors)),
        "maximum_phase_reversal_ring_symmetry_error_c": float(max(symmetry_errors)),
        "native_node_reproduction_maximum_errors": node_reproduction_errors,
        "operator_linearity_maximum_errors_c": linearity_errors,
        "maximum_operator_linearity_error_c": float(max(linearity_errors.values())),
        "all_ring_cell_counts_equal_8r": bool(all(counts_ok.values())),
        "ring_cell_counts": {f"ring{r}": 8 * r for r in RINGS},
        "band_cell_counts": {
            name: int(sum(8 * ring for ring in rings)) for name, rings in BANDS.items()
        },
        "all_delivered_source_values_negative_and_nonzero": bool(
            np.all(np.asarray(source_values) < 0.0)
        ),
    }
    return phase_frame, validation


def summarize_phase_sweep(frame: pd.DataFrame) -> pd.DataFrame:
    zones = ["Source"] + [f"Ring {ring}" for ring in RINGS] + list(BANDS)
    zone_keys = ["source"] + [f"ring{ring}" for ring in RINGS] + [
        name.split()[0].lower() for name in BANDS
    ]
    n_cells = [1] + [8 * ring for ring in RINGS] + [
        sum(8 * ring for ring in rings) for rings in BANDS.values()
    ]
    output: list[dict[str, Any]] = []
    for (support, resampler), group in frame.groupby(
        ["support_model", "resampler"], sort=False
    ):
        for zone, key, cells in zip(zones, zone_keys, n_cells):
            row: dict[str, Any] = {
                "support_model": support,
                "resampler": resampler,
                "zone": zone,
                "cells": cells,
                "phase_combinations": len(group),
            }
            for metric in ("literal_c", "source_ratio", "source_anchored_c"):
                column = (
                    {
                        "literal_c": "source_literal_c",
                        "source_ratio": "source_ratio",
                        "source_anchored_c": "source_anchored_c",
                    }[metric]
                    if key == "source"
                    else f"{key}_{metric}"
                )
                values = group[column].to_numpy(dtype=float)
                row[f"{metric}_min"] = float(np.min(values))
                row[f"{metric}_p05"] = float(np.quantile(values, QUANTILES[0]))
                row[f"{metric}_median"] = float(np.quantile(values, QUANTILES[1]))
                row[f"{metric}_p95"] = float(np.quantile(values, QUANTILES[2]))
                row[f"{metric}_max"] = float(np.max(values))
            output.append(row)
    return pd.DataFrame(output)


def pooled_zone_summary(frame: pd.DataFrame, zone_key: str) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for metric in ("literal_c", "source_ratio", "source_anchored_c"):
        values = frame[f"{zone_key}_{metric}"].to_numpy(dtype=float)
        output[metric] = {
            "minimum": float(np.min(values)),
            "p05": float(np.quantile(values, 0.05)),
            "median": float(np.median(values)),
            "p95": float(np.quantile(values, 0.95)),
            "maximum": float(np.max(values)),
        }
    return output


def scenario_band_summary(frame: pd.DataFrame) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for (support, resampler), group in frame.groupby(
        ["support_model", "resampler"], sort=False
    ):
        row: dict[str, Any] = {
            "support_model": support,
            "resampler": resampler,
            "delivered_source_literal_c_median": float(
                np.median(group["source_literal_c"])
            ),
        }
        for band in ("near", "middle", "far"):
            for metric in ("literal_c", "source_ratio", "source_anchored_c"):
                values = group[f"{band}_{metric}"].to_numpy(dtype=float)
                row[f"{band}_{metric}_p05"] = float(np.quantile(values, 0.05))
                row[f"{band}_{metric}_median"] = float(np.median(values))
                row[f"{band}_{metric}_p95"] = float(np.quantile(values, 0.95))
        output.append(row)
    return output


def plot_results(
    summary: pd.DataFrame,
    direct_effect_c: float,
    out_path: Path,
) -> None:
    colors = {
        "square_100m": "#1565C0",
        "gaussian_fwhm_100m": "#D55E00",
    }
    linestyles = {
        "nearest": "-",
        "bilinear": "--",
        "bicubic_keys_a-0.5": ":",
    }
    markers = {"nearest": "o", "bilinear": "s", "bicubic_keys_a-0.5": "^"}
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    for (support, resampler), group in summary.groupby(
        ["support_model", "resampler"], sort=False
    ):
        rings = group[group["zone"].isin([f"Ring {r}" for r in RINGS])].copy()
        rings["ring"] = rings["zone"].str.extract(r"(\d+)").astype(int)
        rings = rings.sort_values("ring")
        color = colors[support]
        style = linestyles[resampler]
        marker = markers[resampler]
        label = f"{SUPPORT_LABELS[support]}, {RESAMPLER_LABELS[resampler]}"
        axes[0].plot(
            rings["ring"],
            rings["source_ratio_median"],
            color=color,
            linestyle=style,
            marker=marker,
            markersize=4,
            linewidth=1.7,
            label=label,
        )
        axes[0].fill_between(
            rings["ring"].to_numpy(),
            rings["source_ratio_p05"].to_numpy(),
            rings["source_ratio_p95"].to_numpy(),
            color=color,
            alpha=0.07,
        )

        bands = group[group["zone"].isin(BANDS)].copy().set_index("zone").loc[list(BANDS)]
        literal_zones = (
            group[group["zone"].isin(["Source", *BANDS])]
            .copy()
            .set_index("zone")
            .loc[["Source", *BANDS]]
        )
        scenario_index = list(SUPPORTS).index(support) * 3 + list(RESAMPLERS).index(resampler)
        offsets = np.linspace(-0.30, 0.30, 6)
        x = np.arange(3) + offsets[scenario_index]
        median = bands["source_anchored_c_median"].to_numpy()
        low = median - bands["source_anchored_c_p05"].to_numpy()
        high = bands["source_anchored_c_p95"].to_numpy() - median
        axes[1].errorbar(
            x,
            median,
            yerr=np.vstack([low, high]),
            color=color,
            linestyle="none",
            marker=marker,
            markersize=5,
            capsize=2,
            alpha=0.95,
        )

        literal_x = np.arange(4) + offsets[scenario_index]
        literal_median = literal_zones["literal_c_median"].to_numpy()
        literal_low = literal_median - literal_zones["literal_c_p05"].to_numpy()
        literal_high = literal_zones["literal_c_p95"].to_numpy() - literal_median
        axes[2].errorbar(
            literal_x,
            literal_median,
            yerr=np.vstack([literal_low, literal_high]),
            color=color,
            linestyle="none",
            marker=marker,
            markersize=5,
            capsize=2,
            alpha=0.95,
        )

    axes[0].axhline(0.0, color="0.4", linewidth=0.8)
    axes[0].set_xticks(RINGS)
    axes[0].set_xlabel("Chebyshev ring")
    axes[0].set_ylabel("Ring mean / delivered source")
    axes[0].set_title("A  Source-normalized leakage profile")
    axes[0].grid(axis="y", alpha=0.2)

    axes[1].axhline(0.0, color="0.4", linewidth=0.8)
    axes[1].axhline(direct_effect_c, color="0.5", linewidth=0.9, linestyle="--")
    axes[1].set_xticks(np.arange(3), ["R1--R3", "R4--R5", "R6--R8"])
    axes[1].set_ylabel("Apparent band-average LST change (°C)")
    axes[1].set_title("B  Source anchored to preferred trajectory average")
    axes[1].grid(axis="y", alpha=0.2)

    axes[2].axhline(0.0, color="0.4", linewidth=0.8)
    axes[2].set_xticks(
        np.arange(4), ["Source", "R1--R3", "R4--R5", "R6--R8"]
    )
    axes[2].set_ylabel("Delivered LST change (°C)")
    axes[2].set_title("C  Literal physical-source injection")
    axes[2].grid(axis="y", alpha=0.2)

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=colors[support],
            linestyle=linestyles[resampler],
            marker=markers[resampler],
            markersize=4,
            label=f"{SUPPORT_LABELS[support]}, {RESAMPLER_LABELS[resampler]}",
        )
        for support in SUPPORTS
        for resampler in RESAMPLERS
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.03),
    )
    fig.suptitle(
        "Conditional native-support/resampling scenarios under zero physical spillover",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def fmt_num(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def build_tex(scenarios: list[dict[str, Any]], phases_per_scenario: int) -> str:
    lines = [
        "% Auto-generated by scripts/phase6_wp6_operator_envelope.py",
        "\\begin{newrevision}",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Conditional no-physical-spillover operator scenarios. Entries are phase-sweep medians with 5th--95th percentiles in brackets. The source-anchored near-band column rescales each realization so that its delivered source equals the preferred sustained-run direct-trajectory average; the literal column instead imposes that average on the physical source footprint before native support and interpolation. These transparent scenarios are neither a reconstruction of the unavailable product pipeline nor formal bounds.}",
        "\\label{tab:operator-envelope}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{llccc}",
        "\\toprule",
        "Native support & Interpolation & Delivered source, literal ($^\\circ$C) & Near/source ratio & Near, source-anchored ($^\\circ$C) \\\\",
        "\\midrule",
    ]
    for row in scenarios:
        support = SUPPORT_LABELS[row["support_model"]].replace("100 m", "100~m")
        resampler = RESAMPLER_LABELS[row["resampler"]]
        source = row["delivered_source_literal_c_median"]
        ratio = row["near_source_ratio_median"]
        ratio_lo = row["near_source_ratio_p05"]
        ratio_hi = row["near_source_ratio_p95"]
        anchor = row["near_source_anchored_c_median"]
        anchor_lo = row["near_source_anchored_c_p05"]
        anchor_hi = row["near_source_anchored_c_p95"]
        lines.append(
            f"{support} & {resampler} & {fmt_num(source)} & "
            f"{fmt_num(ratio)} [{fmt_num(ratio_lo)}, {fmt_num(ratio_hi)}] & "
            f"{fmt_num(anchor)} [{fmt_num(anchor_lo)}, {fmt_num(anchor_hi)}] \\\\" 
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            f"\\begin{{minipage}}{{0.98\\linewidth}}\\footnotesize Each scenario uses {phases_per_scenario:,} midpoint grid phases. Near denotes the pixel-weighted mean over exact Chebyshev Rings 1--3. Bicubic denotes the explicitly assumed Keys kernel with $a=-0.5$. Intervals summarize unknown grid phase only and are not confidence intervals.\\end{{minipage}}",
            "\\end{table}",
            "\\end{newrevision}",
            "",
        ]
    )
    return "\n".join(lines)


def build_markdown(report: dict[str, Any]) -> str:
    direct = report["injected_direct_effect_c"]
    pooled = report["pooled_scenario_phase_results"]
    near = pooled["near"]
    middle = pooled["middle"]
    far = pooled["far"]
    comparator = report.get("wp7_contextual_comparators_c") or {}

    def interval(record: dict[str, float], digits: int = 3) -> str:
        return (
            f"{record['median']:.{digits}f} "
            f"(5th--95th: {record['p05']:.{digits}f} to {record['p95']:.{digits}f}; "
            f"full scenario-phase range: {record['minimum']:.{digits}f} to "
            f"{record['maximum']:.{digits}f})"
        )

    lines = [
        "# WP6 conditional no-physical-spillover operator envelope",
        "",
        f"Generated: `{report['generated_at']}`",
        "",
        "## Decision",
        "",
        "A transparent conditional scenario envelope is complete. It is **not** an exact "
        "product-specific replay and is **not** a formal bound. Audited metadata from a "
        "July 2016 GeoTIFF identify the final affine, but the upstream Landsat grid geometry, "
        "point-spread response, USGS/GEE interpolation sequence, and historical export "
        "settings remain unavailable.",
        "",
        "The exercise nevertheless demonstrates why the short-distance neighborhood "
        "coefficients cannot be interpreted as physical cooling without qualification: "
        "plausible support and interpolation assumptions can place a nonzero source-local "
        "signal into neighboring delivered pixels even when the physical field outside "
        "the source footprint is fixed at zero.",
        "",
        "## Documented final-grid input",
        "",
        f"- Grid metadata: `{report['raster_metadata']['source_metadata']}` "
        f"(audited source file `{report['raster_metadata']['source_file']}`).",
        f"- Size and CRS: {report['raster_metadata']['width']:,} columns × "
        f"{report['raster_metadata']['height']:,} rows, EPSG:"
        f"{report['raster_metadata']['epsg']}.",
        f"- Pixel scale in the file: "
        f"{report['raster_metadata']['model_pixel_scale'][0]:.15f}° × "
        f"{report['raster_metadata']['model_pixel_scale'][1]:.15f}°.",
        f"- Representative local dimensions at the audited center pixel: "
        f"{report['raster_metadata']['representative_pixel']['east_west_width_m']:.3f} m "
        f"east--west × "
        f"{report['raster_metadata']['representative_pixel']['north_south_height_m']:.3f} m "
        "north--south.",
        "",
        "## Scenario design",
        "",
        f"A {direct:.6f} °C physical change is imposed only on the representative "
        "final-grid source footprint. Native support is either a normalized 100 m square "
        "average or a normalized Gaussian with 100 m FWHM. Native samples are then mapped "
        "to final-grid centers by nearest-neighbor, bilinear, or explicitly defined Keys "
        "bicubic interpolation (a = -0.5). The native lattice is assumed locally axis "
        "aligned; its unknown x/y phase is swept over "
        f"{report['validation']['phases_per_axis']} × "
        f"{report['validation']['phases_per_axis']} midpoint positions for each of the six "
        "operator scenarios.",
        "",
        "- **Literal scale:** the preferred sustained-run direct-trajectory average is the physical source-footprint "
        "change before native support, so both the delivered source and rings are attenuated.",
        "- **Source-anchored scale:** every realization is renormalized so the delivered "
        "source equals the preferred sustained-run direct-trajectory average. This scale-free comparison "
        "shows leakage relative to an observed delivered source; it does not estimate the "
        "true physical source temperature.",
        "",
        "## Pooled scenario-phase results",
        "",
        f"- Near band (Rings 1--3), source ratio: {interval(near['source_ratio'])}.",
        f"- Near band, source-anchored: {interval(near['source_anchored_c'])} °C.",
        f"- Near band, literal physical injection: {interval(near['literal_c'])} °C.",
        f"- Middle band (Rings 4--5), source-anchored: "
        f"{interval(middle['source_anchored_c'])} °C.",
        f"- Far band (Rings 6--8), source-anchored: "
        f"{interval(far['source_anchored_c'])} °C.",
        "",
    ]
    if comparator:
        strict = comparator.get("strict_same_month_excluded_cem3_min25")
        preferred = comparator.get("preferred_fixed_cem3_min50")
        lines.extend(
            [
                "For scale only, the WP7 fixed-receiver average is "
                f"{preferred:.3f} °C in the preferred specification and "
                f"{strict:.3f} °C after excluding same-month neighborhood establishment. "
                "These empirical event-study contrasts are not mechanically commensurate "
                "with the synthetic ring means. Any numerical overlap is therefore a "
                "warning about possible artifact magnitude, not an attribution or a "
                "decomposition of the WP7 coefficient.",
                "",
            ]
        )
    lines.extend(
        [
            "## Scenario-specific near-band summary",
            "",
            "| Native support | Interpolation | Delivered source, literal °C | Near/source ratio, median [5th, 95th] | Near anchored °C, median [5th, 95th] | Near literal °C, median [5th, 95th] |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["scenario_band_summary"]:
        lines.append(
            f"| {SUPPORT_LABELS[row['support_model']]} | "
            f"{RESAMPLER_LABELS[row['resampler']]} | "
            f"{row['delivered_source_literal_c_median']:.3f} | "
            f"{row['near_source_ratio_median']:.3f} "
            f"[{row['near_source_ratio_p05']:.3f}, {row['near_source_ratio_p95']:.3f}] | "
            f"{row['near_source_anchored_c_median']:.3f} "
            f"[{row['near_source_anchored_c_p05']:.3f}, {row['near_source_anchored_c_p95']:.3f}] | "
            f"{row['near_literal_c_median']:.3f} "
            f"[{row['near_literal_c_p05']:.3f}, {row['near_literal_c_p95']:.3f}] |"
        )
    lines.extend(
        [
            "",
            "## Validation checks",
            "",
            f"- Interpolation partition-of-unity maximum error: "
            f"{report['validation']['maximum_interpolation_partition_of_unity_error']:.3e}.",
            f"- Square-support mass maximum relative error: "
            f"{report['validation']['maximum_square_support_mass_relative_error']:.3e}.",
            f"- Phase-reversal ring-symmetry maximum error: "
            f"{report['validation']['maximum_phase_reversal_ring_symmetry_error_c']:.3e} °C.",
            f"- Native-node interpolation reproduction maximum error: "
            f"{max(report['validation']['native_node_reproduction_maximum_errors'].values()):.3e}.",
            f"- Operator linearity maximum error: "
            f"{report['validation']['maximum_operator_linearity_error_c']:.3e} °C.",
            f"- Exact-ring cell counts equal 8r: "
            f"`{str(report['validation']['all_ring_cell_counts_equal_8r']).lower()}`.",
            f"- Every delivered source is negative and nonzero: "
            f"`{str(report['validation']['all_delivered_source_values_negative_and_nonzero']).lower()}`.",
            "",
            "## Interpretation limits",
            "",
            "The extrema above span only the six named operators, their assumed 100 m "
            "supports, and grid phase. They do not span unknown scene-grid rotation, the "
            "actual TIRS point-spread function, USGS Level-2 reconstruction details, any "
            "second GEE export operation, masking/compositing, or heterogeneous multi-pixel "
            "treatment geometry. No probability weights are attached to the scenarios. "
            "Accordingly, call this a **conditional operator envelope** or **scenario "
            "stress test**, never a product-specific placebo, estimated artifact share, or "
            "upper/lower bound.",
            "",
            "## Artifacts",
            "",
            f"- Full phase sweep: `{report['artifacts']['phase_sweep_csv']}`",
            f"- Quantile summary: `{report['artifacts']['summary_csv']}`",
            f"- Machine-readable report: `{report['artifacts']['json']}`",
            f"- Generated LaTeX table: `{report['artifacts']['tex']}`",
            f"- Figure: `{report['artifacts']['figure']}`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    ensure_dirs()
    metadata = read_grid_metadata(GRID_METADATA)
    direct_effect_c, direct_source = read_direct_effect(args.direct_effect_c)
    if direct_effect_c >= 0.0:
        raise ValueError("The injected cooling contrast must be negative")

    phase_frame, validation = run_phase_sweep(
        metadata, direct_effect_c, args.phases_per_axis
    )
    summary = summarize_phase_sweep(phase_frame)
    scenarios = scenario_band_summary(phase_frame)

    phase_path = REVISION_REPORT_DIR / "wp6_operator_envelope_phase_sweep.csv"
    summary_path = REVISION_REPORT_DIR / "wp6_operator_envelope_summary.csv"
    json_path = REVISION_REPORT_DIR / "wp6_operator_envelope_audit.json"
    markdown_path = REVISION_REPORT_DIR / "wp6_operator_envelope_audit.md"
    tex_path = SUBMISSION_GENERATED_DIR / "wp6_operator_envelope_summary.tex"
    figure_path = FIGS_DIR / "wp6_operator_envelope.png"

    phase_frame.to_csv(phase_path, index=False, float_format="%.12g")
    summary.to_csv(summary_path, index=False, float_format="%.12g")
    plot_results(summary, direct_effect_c, figure_path)

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "work_package": 6,
        "analysis_scope": "conditional no-physical-spillover operator envelope",
        "status": "conditional_scenario_envelope_complete_exact_product_replay_unavailable",
        "interpretation": (
            "Conditional operator-envelope stress test; not a product-specific placebo, "
            "estimated artifact share, formal bound, or physical spillover estimate."
        ),
        "documented_inputs": {
            "lst_basis": "Landsat 8 Collection 2 Tier 1 Level-2 ST_B10",
            "native_thermal_sampling_m": NATIVE_SPACING_M,
            "final_grid": "read from audited representative July 2016 grid metadata",
            "available_gee_code_does_not_recover_historical_export_operator": True,
        },
        "assumptions": {
            "physical_null": (
                "temperature change only within one final-grid source-pixel footprint; "
                "zero physical change outside it"
            ),
            "native_support_models": list(SUPPORTS),
            "gaussian_fwhm_m": GAUSSIAN_FWHM_M,
            "gaussian_sigma_m": GAUSSIAN_SIGMA_M,
            "resamplers": list(RESAMPLERS),
            "bicubic_definition": "Keys cubic convolution with a=-0.5",
            "native_lattice_orientation": "locally aligned with final-grid axes",
            "native_grid_phase": "unknown; swept across one 100 m cell in x and y",
            "stages": 1,
            "compositing_and_missingness": "not simulated",
        },
        "unavailable_product_specific_inputs": [
            "historical native scene-grid affine and orientation",
            "actual TIRS point-spread response",
            "USGS Collection 2 Level-2 reconstruction/resampling details",
            "historical GEE export projection and interpolation settings",
            "whether a second interpolation/reprojection stage occurred",
            "monthly scene membership, masks, and compositing operator",
        ],
        "raster_metadata": metadata,
        "injected_direct_effect_c": direct_effect_c,
        "injected_direct_effect_source": direct_source,
        "scales": {
            "literal_c": (
                "preferred sustained-run direct-trajectory average imposed on physical source footprint before "
                "support and interpolation"
            ),
            "source_ratio": "delivered ring or band mean divided by delivered source",
            "source_anchored_c": (
                "source_ratio multiplied by the preferred sustained-run direct-trajectory average, thereby anchoring "
                "the delivered source to that average"
            ),
        },
        "validation": validation,
        "scenario_band_summary": scenarios,
        "pooled_scenario_phase_results": {
            "near": pooled_zone_summary(phase_frame, "near"),
            "middle": pooled_zone_summary(phase_frame, "middle"),
            "far": pooled_zone_summary(phase_frame, "far"),
        },
        "wp7_contextual_comparators_c": read_wp7_comparators(),
        "artifacts": {
            "phase_sweep_csv": str(phase_path),
            "summary_csv": str(summary_path),
            "json": str(json_path),
            "markdown": str(markdown_path),
            "tex": str(tex_path),
            "figure": str(figure_path),
        },
    }
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    markdown_path.write_text(build_markdown(report) + "\n")
    tex_path.write_text(
        build_tex(scenarios, validation["phase_combinations_per_scenario"])
    )

    print(f"Saved {phase_path}")
    print(f"Saved {summary_path}")
    print(f"Saved {json_path}")
    print(f"Saved {markdown_path}")
    print(f"Saved {tex_path}")
    print(f"Saved {figure_path}")
    near = report["pooled_scenario_phase_results"]["near"]
    print(
        "Pooled near/source ratio: "
        f"median={near['source_ratio']['median']:.6f}, "
        f"p05={near['source_ratio']['p05']:.6f}, "
        f"p95={near['source_ratio']['p95']:.6f}, "
        f"range=[{near['source_ratio']['minimum']:.6f}, "
        f"{near['source_ratio']['maximum']:.6f}]"
    )
    print(
        "Pooled source-anchored near signal (C): "
        f"median={near['source_anchored_c']['median']:.6f}, "
        f"p05={near['source_anchored_c']['p05']:.6f}, "
        f"p95={near['source_anchored_c']['p95']:.6f}, "
        f"range=[{near['source_anchored_c']['minimum']:.6f}, "
        f"{near['source_anchored_c']['maximum']:.6f}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
