#!/usr/bin/env python3
"""WP6 extended receiver-side spatial association audit.

This script extends the submitted receiver-centered exact-ring analysis from Rings 1--3
to Rings 1--8, fits a joint ring profile, evaluates cumulative uniform and inverse-ring-
distance kernels at radii 3, 5, and 8, and strengthens spatial diagnostics.

The working grid is 27.3 m east-west by 30.0 m north-south. Exact Chebyshev rings are
therefore bands rather than circles. The joint model supplies a source-to-receiver
distance profile because the source/receiver adjacency relation is symmetric, although
the regression remains indexed by receiver pixels and is associational.

Inference includes pixel and 1/2/4 km spatial-block covariance. For the joint model it
also reports Conley-style spatial HAC covariance with Bartlett kernels at 120, 240, and
500 m. The latter is applied to pixel-level time-aggregated score vectors, allowing
arbitrary serial dependence within pixels.

An exact product-specific no-spillover/resampling replay is not possible because the
historical scene-grid geometry, thermal point-spread response, and complete export and
resampling chain are unavailable. A separate conditional operator-envelope analysis
therefore reports transparent assumed support/interpolation scenarios without claiming
to reproduce the historical operator.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[1] / "reports" / "cache" / "matplotlib"),
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pyproj import Transformer
from scipy import stats
from scipy.signal import fftconvolve

import phase6_spatial_spillovers as phase6
from revision_paths import REPO_DIR, REVISION_REPORT_DIR, SUBMISSION_GENERATED_DIR


FIGS_DIR = REPO_DIR / "reports" / "Figs"
CACHE_DIR = REPO_DIR / "reports" / "cache" / "phase6_wp6"
TAG = "r8"
RINGS = tuple(range(1, 9))
KERNEL_RADII = (3, 5, 8)
TILE_METERS = (1000, 2000, 4000)
CONLEY_BANDWIDTHS = (120, 240, 500)
MAX_ITER_DEMEAN = 5
ROW_CHUNK = 20_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WP6 extended receiver-model audit")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-rows", type=int, default=2_000_000)
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


def ensure_dirs() -> None:
    for path in (FIGS_DIR, CACHE_DIR, REVISION_REPORT_DIR, SUBMISSION_GENERATED_DIR):
        path.mkdir(parents=True, exist_ok=True)


def ring_offsets(ring: int, dx_m: float, dy_m: float) -> list[tuple[int, int, float]]:
    offsets: list[tuple[int, int, float]] = []
    for dr in range(-ring, ring + 1):
        for dc in range(-ring, ring + 1):
            if dr == 0 and dc == 0:
                continue
            if max(abs(dr), abs(dc)) != ring:
                continue
            distance = math.sqrt((dx_m * dc) ** 2 + (dy_m * dr) ** 2)
            offsets.append((dr, dc, distance))
    return offsets


def build_exact_ring_matrix(
    ring: int,
    grid: np.ndarray,
    row_by_pid: np.ndarray,
    col_by_pid: np.ndarray,
    risk_pixels: np.ndarray,
    expanded_pixels: np.ndarray,
    dx_m: float,
    dy_m: float,
) -> tuple[sp.csr_matrix, dict]:
    exp_idx_by_pid = np.full(row_by_pid.size, -1, dtype=np.int32)
    exp_idx_by_pid[expanded_pixels] = np.arange(expanded_pixels.size, dtype=np.int32)
    risk_rows = row_by_pid[risk_pixels]
    risk_cols = col_by_pid[risk_pixels]
    n_rows, n_cols = grid.shape

    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    distances: list[float] = []
    for dr, dc, distance in ring_offsets(ring, dx_m, dy_m):
        valid = (
            (risk_rows + dr >= 0)
            & (risk_rows + dr < n_rows)
            & (risk_cols + dc >= 0)
            & (risk_cols + dc < n_cols)
        )
        base = np.flatnonzero(valid).astype(np.int32, copy=False)
        if base.size == 0:
            continue
        nbr_pid = grid[risk_rows[valid] + dr, risk_cols[valid] + dc]
        present = nbr_pid >= 0
        if not np.any(present):
            continue
        row_parts.append(base[present])
        col_parts.append(exp_idx_by_pid[nbr_pid[present]].astype(np.int32, copy=False))
        distances.append(distance)

    rows = np.concatenate(row_parts)
    cols = np.concatenate(col_parts)
    data = np.ones(rows.size, dtype=np.float32)
    matrix = sp.csr_matrix(
        (data, (rows, cols)),
        shape=(risk_pixels.size, expanded_pixels.size),
        dtype=np.float32,
    )
    static_count = np.asarray(matrix @ np.ones(matrix.shape[1], dtype=np.float32)).reshape(-1)
    offsets = ring_offsets(ring, dx_m, dy_m)
    geometry = {
        "ring": ring,
        "theoretical_pixels_full_ring": 8 * ring,
        "minimum_center_distance_m": float(min(x[2] for x in offsets)),
        "maximum_center_distance_m": float(max(x[2] for x in offsets)),
        "mean_center_distance_m": float(np.mean([x[2] for x in offsets])),
        "static_neighbor_count_mean": float(np.mean(static_count)),
        "static_neighbor_count_median": float(np.median(static_count)),
        "static_neighbor_count_p05": float(np.quantile(static_count, 0.05)),
        "static_neighbor_count_p95": float(np.quantile(static_count, 0.95)),
        "matrix_nonzeros": int(matrix.nnz),
    }
    return matrix, geometry


def compute_ring_exposure_and_count(
    ring: int,
    matrix: sp.csr_matrix,
    expanded_ndvi: np.ndarray,
    use_cache: bool,
) -> tuple[Path, Path, dict]:
    exposure_path = CACHE_DIR / f"ring{ring}_mean_{TAG}.npy"
    count_path = CACHE_DIR / f"ring{ring}_valid_count_{TAG}.npy"
    meta_path = CACHE_DIR / f"ring{ring}_mean_{TAG}.json"
    if use_cache and exposure_path.exists() and count_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("shape") == [int(matrix.shape[0]), phase6.T_MONTHS]:
            print(f"  Reusing Ring {ring} exposure and count caches")
            return exposure_path, count_path, meta

    print(f"  Computing Ring {ring} exposure and valid-neighbor counts")
    started = time.time()
    exposure = np.lib.format.open_memmap(
        exposure_path,
        mode="w+",
        dtype=np.float32,
        shape=(matrix.shape[0], phase6.T_MONTHS),
    )
    counts = np.lib.format.open_memmap(
        count_path,
        mode="w+",
        dtype=np.uint8,
        shape=(matrix.shape[0], phase6.T_MONTHS),
    )
    for month in range(phase6.T_MONTHS):
        ndvi = np.asarray(expanded_ndvi[:, month], dtype=np.float32)
        valid = np.isfinite(ndvi)
        numerator = matrix @ np.where(valid, ndvi, 0.0).astype(np.float32, copy=False)
        denominator = matrix @ valid.astype(np.float32, copy=False)
        values = np.full(matrix.shape[0], np.nan, dtype=np.float32)
        np.divide(numerator, denominator, out=values, where=denominator > 0)
        exposure[:, month] = values
        counts[:, month] = np.minimum(denominator, 255).astype(np.uint8, copy=False)
        if (month + 1) % 36 == 0 or month == phase6.T_MONTHS - 1:
            print(f"    Ring {ring}: {month + 1}/{phase6.T_MONTHS} months")
    exposure.flush()
    counts.flush()
    count_mm = np.load(count_path, mmap_mode="r")
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "shape": [int(matrix.shape[0]), phase6.T_MONTHS],
        "mean_valid_neighbors_pixel_month": float(np.mean(count_mm)),
        "median_valid_neighbors_pixel_month": float(np.median(count_mm)),
        "share_pixel_months_with_any_neighbor": float(np.mean(count_mm > 0)),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return exposure_path, count_path, meta


def compute_cumulative_kernel(
    kernel: str,
    radius: int,
    ring_exposure_paths: dict[int, Path],
    ring_count_paths: dict[int, Path],
    shape: tuple[int, int],
    use_cache: bool,
) -> tuple[Path, dict]:
    out_path = CACHE_DIR / f"kernel_{kernel}_r{radius}_{TAG}.npy"
    meta_path = CACHE_DIR / f"kernel_{kernel}_r{radius}_{TAG}.json"
    if use_cache and out_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("shape") == list(shape):
            print(f"  Reusing {kernel} radius-{radius} kernel exposure")
            return out_path, meta

    print(f"  Building {kernel} cumulative kernel at radius {radius}")
    started = time.time()
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=shape)
    for start in range(0, shape[0], ROW_CHUNK):
        stop = min(start + ROW_CHUNK, shape[0])
        numerator = np.zeros((stop - start, shape[1]), dtype=np.float64)
        denominator = np.zeros_like(numerator)
        for ring in range(1, radius + 1):
            exposure = np.load(ring_exposure_paths[ring], mmap_mode="r")[start:stop]
            counts = np.load(ring_count_paths[ring], mmap_mode="r")[start:stop].astype(np.float64)
            ring_weight = 1.0 if kernel == "uniform" else 1.0 / ring
            weight = counts * ring_weight
            valid = np.isfinite(exposure) & (weight > 0)
            numerator += np.where(valid, exposure, 0.0) * weight
            denominator += np.where(valid, weight, 0.0)
        chunk = np.full_like(numerator, np.nan, dtype=np.float64)
        np.divide(numerator, denominator, out=chunk, where=denominator > 0)
        out[start:stop] = chunk.astype(np.float32)
    out.flush()
    mm = np.load(out_path, mmap_mode="r")
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "shape": list(shape),
        "kernel": "uniform pixel" if kernel == "uniform" else "inverse Chebyshev-ring distance",
        "radius_pixels": radius,
        "share_finite": float(np.mean(np.isfinite(mm))),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return out_path, meta


def compute_exact_ring_band(
    name: str,
    rings: tuple[int, ...],
    ring_exposure_paths: dict[int, Path],
    ring_count_paths: dict[int, Path],
    shape: tuple[int, int],
    use_cache: bool,
) -> tuple[Path, dict]:
    out_path = CACHE_DIR / f"band_{name}_{TAG}.npy"
    meta_path = CACHE_DIR / f"band_{name}_{TAG}.json"
    if use_cache and out_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("shape") == list(shape):
            print(f"  Reusing exact-ring band {name}")
            return out_path, meta

    print(f"  Building exact-ring band {name}: Rings {rings}")
    started = time.time()
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=shape)
    for start in range(0, shape[0], ROW_CHUNK):
        stop = min(start + ROW_CHUNK, shape[0])
        numerator = np.zeros((stop - start, shape[1]), dtype=np.float64)
        denominator = np.zeros_like(numerator)
        for ring in rings:
            exposure = np.load(ring_exposure_paths[ring], mmap_mode="r")[start:stop]
            counts = np.load(ring_count_paths[ring], mmap_mode="r")[start:stop].astype(np.float64)
            valid = np.isfinite(exposure) & (counts > 0)
            numerator += np.where(valid, exposure, 0.0) * counts
            denominator += np.where(valid, counts, 0.0)
        chunk = np.full_like(numerator, np.nan, dtype=np.float64)
        np.divide(numerator, denominator, out=chunk, where=denominator > 0)
        out[start:stop] = chunk.astype(np.float32)
    out.flush()
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "shape": list(shape),
        "rings": list(rings),
        "weighting": "equal weight per available source pixel within the band",
        "elapsed_seconds": round(time.time() - started, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return out_path, meta


def compare_exposure_caches(old_path: Path, rebuilt_path: Path, mismatch_diagnosis: str) -> dict:
    if not old_path.exists():
        return {"status": "submitted cache missing", "old_path": str(old_path)}
    old = np.load(old_path, mmap_mode="r")
    rebuilt = np.load(rebuilt_path, mmap_mode="r")
    valid_count = 0
    mismatch_count = 0
    finite_mismatch = 0
    absolute_sum = 0.0
    maximum = 0.0
    for start in range(0, old.shape[0], ROW_CHUNK):
        stop = min(start + ROW_CHUNK, old.shape[0])
        a = np.asarray(old[start:stop])
        b = np.asarray(rebuilt[start:stop])
        finite_a = np.isfinite(a)
        finite_b = np.isfinite(b)
        both = finite_a & finite_b
        difference = np.abs(np.where(both, a - b, 0.0))
        valid_count += int(both.sum())
        mismatch_count += int(np.sum(difference > 1e-6))
        finite_mismatch += int(np.sum(finite_a != finite_b))
        absolute_sum += float(np.sum(difference, dtype=np.float64))
        maximum = max(maximum, float(np.max(difference)))
    return {
        "status": "compared",
        "old_path": str(old_path),
        "rebuilt_path": str(rebuilt_path),
        "finite_pairs": valid_count,
        "share_different_over_1e_6": mismatch_count / valid_count,
        "mean_absolute_difference": absolute_sum / valid_count,
        "maximum_absolute_difference": maximum,
        "finite_status_mismatches": finite_mismatch,
        "diagnosis": mismatch_diagnosis if mismatch_count else "exact match",
    }


def audit_submitted_exposure_caches(
    ring_exposure_paths: dict[int, Path], metric_decay_path: Path
) -> dict:
    output: dict[str, dict] = {}
    for ring in (1, 2, 3):
        old_path = REPO_DIR / "reports" / "cache" / "phase6" / f"exposure_ring{ring}_final.npy"
        output[f"ring{ring}"] = compare_exposure_caches(
            old_path,
            ring_exposure_paths[ring],
            "submitted cache does not reproduce exact-ring mean",
        )
    output["metric_inverse_r3"] = compare_exposure_caches(
        REPO_DIR / "reports" / "cache" / "phase6" / "exposure_decay_final.npy",
        metric_decay_path,
        "submitted cache does not reproduce inverse-metric radius-3 exposure",
    )
    return output


def initialize_transform(
    source_path: Path | None,
    source_array: np.ndarray | None,
    own: np.ndarray | None,
    mask: np.ndarray,
    out_path: Path,
) -> None:
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=mask.shape)
    source = np.load(source_path, mmap_mode="r") if source_path is not None else source_array
    if source is None:
        raise RuntimeError("A source path or array is required")
    for start in range(0, mask.shape[0], ROW_CHUNK):
        stop = min(start + ROW_CHUNK, mask.shape[0])
        values = np.asarray(source[start:stop], dtype=np.float32)
        if own is not None:
            values = values - np.asarray(own[start:stop], dtype=np.float32)
        out[start:stop] = np.where(mask[start:stop], values, 0.0)
    out.flush()


def alternating_demean(path: Path, mask: np.ndarray, iterations: int) -> dict:
    values = np.lib.format.open_memmap(path, mode="r+", dtype=np.float32, shape=mask.shape)
    row_counts = mask.sum(axis=1).astype(np.float64)
    col_counts = mask.sum(axis=0).astype(np.float64)
    row_safe = np.where(row_counts > 0, row_counts, 1.0)
    col_safe = np.where(col_counts > 0, col_counts, 1.0)
    for _ in range(iterations):
        row_mean = values.sum(axis=1, dtype=np.float64) / row_safe
        for start in range(0, mask.shape[0], ROW_CHUNK):
            stop = min(start + ROW_CHUNK, mask.shape[0])
            values[start:stop] -= row_mean[start:stop, None].astype(np.float32)
            values[start:stop] *= mask[start:stop]
        col_mean = values.sum(axis=0, dtype=np.float64) / col_safe
        for start in range(0, mask.shape[0], ROW_CHUNK):
            stop = min(start + ROW_CHUNK, mask.shape[0])
            values[start:stop] -= col_mean[None, :].astype(np.float32)
            values[start:stop] *= mask[start:stop]
    values.flush()
    final_row = values.sum(axis=1, dtype=np.float64) / row_safe
    final_col = values.sum(axis=0, dtype=np.float64) / col_safe
    return {
        "iterations": iterations,
        "max_abs_row_mean": float(np.max(np.abs(final_row[row_counts > 0]))),
        "max_abs_column_mean": float(np.max(np.abs(final_col[col_counts > 0]))),
    }


def prepare_transforms(
    risk_lst: np.ndarray,
    risk_ndvi: np.ndarray,
    exposure_paths: dict[str, Path],
    use_cache: bool,
) -> tuple[np.ndarray, Path, dict[str, Path], dict]:
    shape = risk_lst.shape
    mask_path = CACHE_DIR / f"common_mask_{TAG}.npy"
    mask_meta_path = CACHE_DIR / f"common_mask_{TAG}.json"
    required_variables = ["lst", "own_ndvi", *exposure_paths.keys()]
    cached_mask_valid = False
    if use_cache and mask_path.exists() and mask_meta_path.exists():
        cached_meta = json.loads(mask_meta_path.read_text())
        cached_mask_valid = cached_meta.get("variables_required") == required_variables
    if cached_mask_valid:
        mask = np.load(mask_path, mmap_mode="r")
        mask_meta = cached_meta
        print("  Reusing common receiver-model mask")
    else:
        mask_out = np.lib.format.open_memmap(mask_path, mode="w+", dtype=bool, shape=shape)
        mask_out[:] = np.isfinite(risk_lst) & np.isfinite(risk_ndvi)
        for name, path in exposure_paths.items():
            print(f"    Adding {name} to common mask")
            mask_out[:] &= np.isfinite(np.load(path, mmap_mode="r"))
        mask_out.flush()
        mask = np.load(mask_path, mmap_mode="r")
        mask_meta = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "shape": list(shape),
            "observations": int(mask.sum()),
            "share_of_risk_pixel_months": float(mask.mean()),
            "pixels_with_any_observation": int(mask.any(axis=1).sum()),
            "variables_required": required_variables,
        }
        mask_meta_path.write_text(json.dumps(mask_meta, indent=2) + "\n")

    transform_meta: dict[str, dict] = {}
    y_path = CACHE_DIR / f"y_tilde_common_{TAG}.npy"
    own_path = CACHE_DIR / f"own_ndvi_tilde_common_{TAG}.npy"
    for name, source_array, source_path, own, output in [
        ("outcome", risk_lst, None, None, y_path),
        ("own_ndvi", risk_ndvi, None, None, own_path),
    ]:
        meta_path = output.with_suffix(".json")
        cached_transform_valid = False
        if use_cache and output.exists() and meta_path.exists():
            cached_transform = json.loads(meta_path.read_text())
            cached_transform_valid = cached_transform.get("mask_observations") == mask_meta["observations"]
        if not cached_transform_valid:
            print(f"  Transforming {name}")
            initialize_transform(source_path, source_array, own, mask, output)
            meta = alternating_demean(output, mask, MAX_ITER_DEMEAN)
            meta["mask_observations"] = mask_meta["observations"]
            meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        transform_meta[name] = json.loads(meta_path.read_text())

    x_paths: dict[str, Path] = {"own_ndvi": own_path}
    for name, exposure_path in exposure_paths.items():
        out_path = CACHE_DIR / f"{name}_excess_tilde_common_{TAG}.npy"
        meta_path = out_path.with_suffix(".json")
        cached_transform_valid = False
        if use_cache and out_path.exists() and meta_path.exists():
            cached_transform = json.loads(meta_path.read_text())
            cached_transform_valid = cached_transform.get("mask_observations") == mask_meta["observations"]
        if not cached_transform_valid:
            print(f"  Transforming {name} excess exposure")
            initialize_transform(exposure_path, None, risk_ndvi, mask, out_path)
            meta = alternating_demean(out_path, mask, MAX_ITER_DEMEAN)
            meta["mask_observations"] = mask_meta["observations"]
            meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        transform_meta[name] = json.loads(meta_path.read_text())
        x_paths[f"{name}_excess"] = out_path
    return mask, y_path, x_paths, {"mask": mask_meta, "demeaning": transform_meta}


def crossprod(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(a * b, dtype=np.float64))


def model_fit(
    name: str,
    variables: list[str],
    y_path: Path,
    x_paths: dict[str, Path],
    mask: np.ndarray,
    cluster_codes: dict[str, np.ndarray],
    keep_residual: bool = False,
) -> tuple[dict, dict | None]:
    print(f"  Fitting {name}: {', '.join(variables)}")
    y = np.load(y_path, mmap_mode="r")
    paths = [x_paths[v] for v in variables]
    arrays = [np.load(path, mmap_mode="r") for path in paths]
    k = len(variables)
    xtx = np.empty((k, k), dtype=np.float64)
    xty = np.empty(k, dtype=np.float64)
    for j in range(k):
        xty[j] = crossprod(arrays[j], y)
        for ell in range(j, k):
            xtx[j, ell] = crossprod(arrays[j], arrays[ell])
            xtx[ell, j] = xtx[j, ell]
    beta = np.linalg.solve(xtx, xty)

    residual_path = CACHE_DIR / (f"{name}_residual.npy" if keep_residual else "temporary_residual.npy")
    residual = np.lib.format.open_memmap(residual_path, mode="w+", dtype=np.float32, shape=mask.shape)
    residual[:] = y
    for coefficient, array in zip(beta, arrays):
        residual -= np.float32(coefficient) * array
    residual *= mask
    residual.flush()

    n_obs = int(mask.sum())
    active_rows = mask.any(axis=1)
    sse = float(np.sum(residual * residual, dtype=np.float64))
    sst = float(np.sum(y * y, dtype=np.float64))
    result = {
        "variables": variables,
        "coefficients": {v: float(beta[i]) for i, v in enumerate(variables)},
        "observations": n_obs,
        "pixels": int(active_rows.sum()),
        "within_r2": float(1.0 - sse / sst),
        "condition_number_xtx": float(np.linalg.cond(xtx)),
        "se": {},
        "ci95": {},
        "p_value": {},
        "clusters": {},
    }
    for cluster_name, codes in cluster_codes.items():
        vcov = phase6.cluster_vcov(paths, residual_path, xtx, n_obs, codes, active_rows)
        se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
        groups = int(np.unique(codes[active_rows]).size)
        result["clusters"][cluster_name] = groups
        result["se"][cluster_name] = {v: float(se[i]) for i, v in enumerate(variables)}
        result["ci95"][cluster_name] = {
            v: [float(beta[i] - 1.96 * se[i]), float(beta[i] + 1.96 * se[i])]
            for i, v in enumerate(variables)
        }
        result["p_value"][cluster_name] = {
            v: float(2 * (1 - stats.t.cdf(abs(beta[i] / se[i]), df=max(groups - 1, 1))))
            if se[i] > 0
            else None
            for i, v in enumerate(variables)
        }
    bundle = None
    if keep_residual:
        bundle = {"xtx": xtx, "residual_path": residual_path, "x_paths": paths, "variables": variables}
    return result, bundle


def build_risk_adjacency(
    grid_shape: tuple[int, int],
    risk_rows: np.ndarray,
    risk_cols: np.ndarray,
) -> sp.csr_matrix:
    lookup = np.full(grid_shape, -1, dtype=np.int32)
    lookup[risk_rows, risk_cols] = np.arange(risk_rows.size, dtype=np.int32)
    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            valid = (
                (risk_rows + dr >= 0)
                & (risk_rows + dr < grid_shape[0])
                & (risk_cols + dc >= 0)
                & (risk_cols + dc < grid_shape[1])
            )
            base = np.flatnonzero(valid).astype(np.int32, copy=False)
            neighbor = lookup[risk_rows[valid] + dr, risk_cols[valid] + dc]
            present = neighbor >= 0
            row_parts.append(base[present])
            col_parts.append(neighbor[present])
    rows = np.concatenate(row_parts)
    cols = np.concatenate(col_parts)
    return sp.csr_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, cols)),
        shape=(risk_rows.size, risk_rows.size),
        dtype=np.float32,
    )


def monthly_morans_i(residual_path: Path, mask: np.ndarray, adjacency: sp.csr_matrix) -> dict:
    residual = np.load(residual_path, mmap_mode="r")
    values: list[float] = []
    observations: list[int] = []
    for month in range(mask.shape[1]):
        valid = np.asarray(mask[:, month], dtype=bool)
        z = np.where(valid, residual[:, month], 0.0).astype(np.float64)
        if valid.any():
            z[valid] -= float(np.mean(z[valid]))
        neighbor_count = np.asarray(adjacency @ valid.astype(np.float32)).reshape(-1)
        usable = valid & (neighbor_count > 0)
        spatial_lag = np.zeros_like(z)
        spatial_lag[usable] = (adjacency @ z)[usable] / neighbor_count[usable]
        denominator = float(np.dot(z[usable], z[usable]))
        if denominator <= 0:
            continue
        numerator = float(np.dot(z[usable], spatial_lag[usable]))
        values.append(float(numerator / denominator))
        observations.append(int(usable.sum()))
    arr = np.asarray(values)
    return {
        "definition": "Monthly global Moran's I of binned-distance-model residuals using row-standardized queen adjacency among risk-set pixels",
        "months": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "minimum": float(np.min(arr)),
        "maximum": float(np.max(arr)),
        "p05": float(np.quantile(arr, 0.05)),
        "p95": float(np.quantile(arr, 0.95)),
        "mean_pixels_per_month": float(np.mean(observations)),
        "monthly_values": values,
    }


def conley_kernel(bandwidth_m: int, dx_m: float, dy_m: float) -> np.ndarray:
    max_dc = int(math.ceil(bandwidth_m / dx_m))
    max_dr = int(math.ceil(bandwidth_m / dy_m))
    rows = np.arange(-max_dr, max_dr + 1)
    cols = np.arange(-max_dc, max_dc + 1)
    dc, dr = np.meshgrid(cols, rows)
    distance = np.sqrt((dc * dx_m) ** 2 + (dr * dy_m) ** 2)
    return np.where(distance <= bandwidth_m, 1.0 - distance / bandwidth_m, 0.0).astype(np.float32)


def conley_spatial_hac(
    bundle: dict,
    risk_rows: np.ndarray,
    risk_cols: np.ndarray,
    grid_shape: tuple[int, int],
) -> dict:
    residual = np.load(bundle["residual_path"], mmap_mode="r")
    arrays = [np.load(path, mmap_mode="r") for path in bundle["x_paths"]]
    scores = np.column_stack(
        [np.sum(array * residual, axis=1, dtype=np.float64) for array in arrays]
    )
    bread = np.linalg.inv(bundle["xtx"])
    output: dict[str, dict] = {}
    dx_m, dy_m = bundle["dx_m"], bundle["dy_m"]
    for bandwidth in CONLEY_BANDWIDTHS:
        print(f"  Conley-style spatial HAC: {bandwidth} m")
        kernel = conley_kernel(bandwidth, dx_m, dy_m)
        meat = np.empty((scores.shape[1], scores.shape[1]), dtype=np.float64)
        for column in range(scores.shape[1]):
            field = np.zeros(grid_shape, dtype=np.float32)
            field[risk_rows, risk_cols] = scores[:, column].astype(np.float32)
            smoothed = fftconvolve(field, kernel, mode="same")
            neighbor_scores = smoothed[risk_rows, risk_cols].astype(np.float64)
            meat[:, column] = scores.T @ neighbor_scores
        meat = (meat + meat.T) / 2.0
        vcov = bread @ meat @ bread
        vcov = (vcov + vcov.T) / 2.0
        diagonal = np.diag(vcov)
        se = np.sqrt(np.maximum(diagonal, 0.0))
        eigenvalues = np.linalg.eigvalsh(vcov)
        output[f"{bandwidth}m"] = {
            "kernel": "Bartlett radial",
            "score_aggregation": "pixel-level sum over months; arbitrary serial dependence within pixel",
            "se": {v: float(se[i]) for i, v in enumerate(bundle["variables"])},
            "ci95": {
                v: [
                    float(bundle["beta"][i] - 1.96 * se[i]),
                    float(bundle["beta"][i] + 1.96 * se[i]),
                ]
                for i, v in enumerate(bundle["variables"])
            },
            "minimum_vcov_eigenvalue": float(np.min(eigenvalues)),
        }
    return output


def plot_results(
    separate: dict[str, dict],
    binned: dict,
    kernels: dict[str, dict],
    conley: dict,
    out_path: Path,
) -> None:
    rings = np.arange(1, 9)
    sep_beta = np.array([separate[f"ring{r}"]["coefficients"][f"ring{r}_excess"] for r in rings])
    sep_se = np.array([separate[f"ring{r}"]["se"]["tile_4000m"][f"ring{r}_excess"] for r in rings])
    band_variables = ["band_near_1_3_excess", "band_mid_4_5_excess", "band_far_6_8_excess"]
    band_labels = ["Near: R1--R3", "Middle: R4--R5", "Far: R6--R8"]
    band_beta = np.array([binned["coefficients"][v] for v in band_variables])
    band_se_block = np.array([binned["se"]["tile_4000m"][v] for v in band_variables])
    band_se_conley = np.array([conley["500m"]["se"][v] for v in band_variables])
    band_se = np.maximum(band_se_block, band_se_conley)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    axes[0].errorbar(rings, 0.1 * sep_beta, yerr=1.96 * 0.1 * sep_se, fmt="o-", capsize=3)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("A. Separate exact-ring models")
    axes[0].set_xlabel("Chebyshev ring")
    axes[0].set_ylabel("°C per +0.1 excess NDVI")
    axes[0].set_xticks(rings)

    y_band = np.arange(len(band_labels))
    axes[1].errorbar(
        0.1 * band_beta,
        y_band,
        xerr=1.96 * 0.1 * band_se,
        fmt="o",
        capsize=3,
        color="#A64B2A",
    )
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_yticks(y_band, band_labels)
    axes[1].invert_yaxis()
    axes[1].set_title("B. Joint binned distance profile")
    axes[1].set_xlabel("°C per +0.1 excess NDVI")

    labels: list[str] = []
    betas: list[float] = []
    ses: list[float] = []
    for kernel in ("uniform", "inverse"):
        for radius in KERNEL_RADII:
            key = f"{kernel}_r{radius}"
            var = f"kernel_{key}_excess"
            labels.append(f"{kernel.title()} R{radius}")
            betas.append(0.1 * kernels[key]["coefficients"][var])
            ses.append(0.1 * kernels[key]["se"]["tile_4000m"][var])
    metric_var = "kernel_metric_inverse_r3_excess"
    labels.append("Metric inverse R3")
    betas.append(0.1 * kernels["metric_inverse_r3"]["coefficients"][metric_var])
    ses.append(0.1 * kernels["metric_inverse_r3"]["se"]["tile_4000m"][metric_var])
    y = np.arange(len(labels))
    axes[2].errorbar(betas, y, xerr=1.96 * np.asarray(ses), fmt="o", capsize=3, color="#287271")
    axes[2].axvline(0, color="black", linewidth=0.8)
    axes[2].set_yticks(y, labels)
    axes[2].invert_yaxis()
    axes[2].set_title("C. Kernel and radius sensitivity")
    axes[2].set_xlabel("°C per +0.1 excess NDVI")

    fig.suptitle("Receiver-side spatial association diagnostics")
    fig.text(
        0.5,
        0.01,
        "Separate/kernel bars: 4 km block intervals. Binned bars: max(4 km block, 500 m Conley-style HAC). Associations, not causal spillovers.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def f3(value: float) -> str:
    return f"{value:+.3f}"


def build_tex(report: dict) -> str:
    rows = []
    for ring in RINGS:
        geometry = report["ring_geometry"][f"ring{ring}"]
        separate = report["separate_ring_models"][f"ring{ring}"]
        var = f"ring{ring}_excess"
        rows.append(
            f"{ring} & {geometry['minimum_center_distance_m']:.0f}--{geometry['maximum_center_distance_m']:.0f} & "
            f"{geometry['static_neighbor_count_mean']:.1f} & "
            f"{f3(0.1 * separate['coefficients'][var])} & "
            f"{0.1 * separate['se']['tile_2000m'][var]:.3f} & "
            f"{0.1 * separate['se']['tile_4000m'][var]:.3f} \\\\"
        )
    band_rows = []
    binned = report["binned_distance_model"]
    for label, variable, distance in [
        ("Near: Rings 1--3", "band_near_1_3_excess", "27--122"),
        ("Middle: Rings 4--5", "band_mid_4_5_excess", "109--203"),
        ("Far: Rings 6--8", "band_far_6_8_excess", "164--324"),
    ]:
        conley_se = report["conley_spatial_hac"]["500m"]["se"][variable]
        conservative_se = max(binned["se"]["tile_4000m"][variable], conley_se)
        band_rows.append(
            f"{label} & {distance} & {f3(0.1 * binned['coefficients'][variable])} & "
            f"{0.1 * binned['se']['tile_4000m'][variable]:.3f} & "
            f"{0.1 * conley_se:.3f} & {0.1 * conservative_se:.3f} \\\\"
        )
    kernel_rows = []
    for kernel in ("uniform", "inverse"):
        for radius in KERNEL_RADII:
            key = f"{kernel}_r{radius}"
            model = report["kernel_models"][key]
            var = f"kernel_{key}_excess"
            label = "Uniform" if kernel == "uniform" else "Inverse ring-distance"
            kernel_rows.append(
                f"{label} & {radius} & {f3(0.1 * model['coefficients'][var])} & "
                f"{0.1 * model['se']['tile_1000m'][var]:.3f} & "
                f"{0.1 * model['se']['tile_2000m'][var]:.3f} & "
                f"{0.1 * model['se']['tile_4000m'][var]:.3f} \\\\"
            )
    metric_model = report["kernel_models"]["metric_inverse_r3"]
    metric_var = "kernel_metric_inverse_r3_excess"
    kernel_rows.append(
        f"Inverse metric distance & 3 & {f3(0.1 * metric_model['coefficients'][metric_var])} & "
        f"{0.1 * metric_model['se']['tile_1000m'][metric_var]:.3f} & "
        f"{0.1 * metric_model['se']['tile_2000m'][metric_var]:.3f} & "
        f"{0.1 * metric_model['se']['tile_4000m'][metric_var]:.3f} \\\\"
    )
    return f"""% Auto-generated by scripts/phase6_wp6_receiver_audit.py.
% Do not edit numerical values by hand.
\\begin{{table}}[htbp]
\\centering
\\caption{{Extended separate exact-ring receiver models. Distance is the range of center-to-center distances within each Chebyshev band; counts are the mean number of geometrically available source pixels. Coefficients are \\degC{{}} per 0.1 excess neighborhood NDVI. All models include receiver and month fixed effects and own-pixel NDVI. Because each row uses a different, progressively smoother exposure, these coefficients are not a radial decay curve.}}
\\label{{tab:wp6-rings}}
\\scriptsize
\\begin{{tabular}}{{rrrrrr}}
\\toprule
Ring & Distance (m) & Mean source pixels & Coefficient & SE (2 km) & SE (4 km) \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{table}}[htbp]
\\centering
\\caption{{Joint binned source-to-receiver distance profile. The three mutually exclusive bands enter one model with own-pixel NDVI plus receiver and month fixed effects. Coefficients are \\degC{{}} per 0.1 excess band NDVI. The conservative standard error is the larger of the 4 km block and 500 m Conley-style spatial-HAC estimates.}}
\\label{{tab:wp6-distance-bins}}
\\scriptsize
\\begin{{tabular}}{{lrrrrr}}
\\toprule
Band & Distance (m) & Coefficient & SE (4 km) & SE (Conley 500 m) & Conservative SE \\\\
\\midrule
{chr(10).join(band_rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{table}}[htbp]
\\centering
\\caption{{Cumulative-kernel and radius sensitivity. Coefficients are \\degC{{}} per 0.1 excess neighborhood NDVI. Spatial-block standard errors are shown at three block sizes. Uniform kernels give each available pixel equal weight; inverse ring-distance kernels weight exact-ring means by $1/r$.}}
\\label{{tab:wp6-kernels}}
\\scriptsize
\\begin{{tabular}}{{lrrrrr}}
\\toprule
Kernel & Radius & Coefficient & SE (1 km) & SE (2 km) & SE (4 km) \\\\
\\midrule
{chr(10).join(kernel_rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def build_markdown(report: dict) -> str:
    binned = report["binned_distance_model"]
    lines = [
        "# WP6 receiver-side spatial association audit",
        "",
        "## Locked interpretation",
        "",
        "The receiver models estimate within-pixel associations between receiver LST and surrounding NDVI, conditional on own NDVI plus receiver and month fixed effects. They do not identify causal cooling, a physical mechanism, or a product-specific point-spread function.",
        "",
        "## Exact-ring extension",
        "",
        "| Ring | Distance range (m) | Mean pixels | Separate °C per 0.1 |",
        "|---:|---:|---:|---:|",
    ]
    for ring in RINGS:
        geom = report["ring_geometry"][f"ring{ring}"]
        separate = report["separate_ring_models"][f"ring{ring}"]
        var = f"ring{ring}_excess"
        lines.append(
            f"| {ring} | {geom['minimum_center_distance_m']:.0f}–{geom['maximum_center_distance_m']:.0f} | "
            f"{geom['static_neighbor_count_mean']:.1f} | {0.1 * separate['coefficients'][var]:+.3f} |"
        )
    lines.extend(
        [
            "",
            "Separate-ring coefficients mix distance with progressively stronger spatial averaging, so their growth cannot be read as outward amplification. The fully joint eight-ring model is also not interpretable: its X'X condition number is "
            f"{report['joint_ring_model']['condition_number_xtx']:.0f} and adjacent-ring coefficients oscillate sharply. We therefore retain it as a disclosed multicollinearity diagnostic and use three mutually exclusive joint bands for the distance profile.",
            "",
            "## Joint binned source-to-receiver profile",
            "",
            "| Band | Distance range (m) | °C per 0.1 excess NDVI | 4 km SE | Conley 500 m SE |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label, variable, distance in [
        ("Near, Rings 1–3", "band_near_1_3_excess", "27–122"),
        ("Middle, Rings 4–5", "band_mid_4_5_excess", "109–203"),
        ("Far, Rings 6–8", "band_far_6_8_excess", "164–324"),
    ]:
        lines.append(
            f"| {label} | {distance} | {0.1 * binned['coefficients'][variable]:+.3f} | "
            f"{0.1 * binned['se']['tile_4000m'][variable]:.3f} | "
            f"{0.1 * report['conley_spatial_hac']['500m']['se'][variable]:.3f} |"
        )
    lines.extend(
        [
            "",
            "The binned profile is the preferred distance diagnostic because all bands enter simultaneously. It is not monotone: the near band is approximately zero, the middle band is positive, and the far band is negative. This incoherence, together with collinearity, means the receiver models do not establish a physical cooling-decay profile or causal neighborhood spillover.",
            "",
            "## Submitted exposure-cache audit",
            "",
        ]
    )
    for ring in (1, 2, 3):
        audit = report["submitted_exposure_cache_audit"][f"ring{ring}"]
        lines.append(
            f"- Ring {ring}: {audit['diagnosis']}; {100 * audit['share_different_over_1e_6']:.2f}% of finite pixel-month values differ, mean absolute difference {audit['mean_absolute_difference']:.4f}."
        )
    decay_audit = report["submitted_exposure_cache_audit"]["metric_inverse_r3"]
    lines.append(
        f"- Inverse-metric radius 3: {decay_audit['diagnosis']}; {100 * decay_audit['share_different_over_1e_6']:.2f}% of finite pixel-month values differ, mean absolute difference {decay_audit['mean_absolute_difference']:.4f}."
    )
    lines.extend(
        [
            "",
            "Fresh exposures were rebuilt from raw neighboring NDVI values. The submitted Ring 1 and Ring 2 cache files are not reused; Ring 3 reproduces exactly. This cache-identity failure explains why revised separate Ring 1 and Ring 2 coefficients need not equal the submitted table.",
            f"The submitted inverse-metric radius-3 exposure audit returns: {report['submitted_exposure_cache_audit']['metric_inverse_r3']['diagnosis']}.",
            "",
            "## Residual spatial dependence",
            "",
            f"Monthly Moran's I for the binned-distance-model residuals averages {report['residual_morans_i']['mean']:.3f} (median {report['residual_morans_i']['median']:.3f}; range {report['residual_morans_i']['minimum']:.3f} to {report['residual_morans_i']['maximum']:.3f}). Residual spatial structure therefore remains material, and small pixel-clustered standard errors are not defensible.",
            "",
            "## Product-specific replay limitation",
            "",
            "The exact product-specific direct-effect/resampling replay is unavailable because the historical scene-grid geometry, thermal point-spread response, export/reprojection settings, and complete monthly compositing operator were not retained. The separate conditional operator-envelope analysis instead reports six transparent support/interpolation scenarios and does not treat them as an exact replay.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    ensure_dirs()
    use_cache = not args.no_cache
    started = time.time()

    risk_meta = phase6.find_riskset_cache_meta(phase6.PHASE5E_CACHE_DIR, 0.2, 3)
    risk_pixels, risk_ndvi, risk_lst = phase6.load_riskset_matrices(risk_meta)
    coords_pid, lon_all, lat_all = phase6.load_full_coordinates()
    lon_vals, lat_vals, grid, row_by_pid, col_by_pid = phase6.build_grid_index(coords_pid, lon_all, lat_all)
    midpoint_lat = float((lat_vals.min() + lat_vals.max()) / 2.0)
    dx_m = 111_320.0 * math.cos(math.radians(midpoint_lat)) * float(np.median(np.diff(lon_vals)))
    dy_m = 111_320.0 * float(np.median(np.diff(lat_vals)))
    risk_rows = row_by_pid[risk_pixels]
    risk_cols = col_by_pid[risk_pixels]

    expanded_pixels_path = CACHE_DIR / f"expanded_pixels_{TAG}.npy"
    if use_cache and expanded_pixels_path.exists():
        expanded_pixels = np.load(expanded_pixels_path)
        print(f"Reusing radius-8 expanded pixel list ({expanded_pixels.size:,})")
    else:
        expanded_pixels = phase6.build_expanded_pixel_set(
            grid, row_by_pid, col_by_pid, risk_pixels, max(RINGS)
        )
        np.save(expanded_pixels_path, expanded_pixels)
        print(f"Radius-8 expanded pixel list: {expanded_pixels.size:,}")

    params = phase6.Params(
        ndvi_threshold=0.2,
        min_green_months=3,
        max_radius=8,
        lag_months=0,
        tile_meters=TILE_METERS,
        threads=args.threads,
        batch_rows=args.batch_rows,
        max_iter_demean=MAX_ITER_DEMEAN,
        tag=TAG,
        cache_dir=str(CACHE_DIR),
        use_cache=use_cache,
    )
    expanded_ndvi = phase6.build_expanded_ndvi_cache(
        CACHE_DIR / f"expanded_ndvi_{TAG}.npy",
        CACHE_DIR / f"expanded_ndvi_{TAG}.json",
        expanded_pixels,
        params,
    )

    ring_exposure_paths: dict[int, Path] = {}
    ring_count_paths: dict[int, Path] = {}
    ring_geometry: dict[str, dict] = {}
    ring_exposure_meta: dict[str, dict] = {}
    for ring in RINGS:
        matrix, geometry = build_exact_ring_matrix(
            ring,
            grid,
            row_by_pid,
            col_by_pid,
            risk_pixels,
            expanded_pixels,
            dx_m,
            dy_m,
        )
        exposure_path, count_path, meta = compute_ring_exposure_and_count(
            ring, matrix, expanded_ndvi, use_cache
        )
        ring_exposure_paths[ring] = exposure_path
        ring_count_paths[ring] = count_path
        ring_geometry[f"ring{ring}"] = {**geometry, **meta}
        ring_exposure_meta[f"ring{ring}"] = meta
        del matrix

    metric_matrices = phase6.build_neighbor_weights(
        grid,
        row_by_pid,
        col_by_pid,
        risk_pixels,
        expanded_pixels,
        3,
        dx_m,
        dy_m,
    )
    metric_decay_path = CACHE_DIR / f"metric_inverse_r3_{TAG}.npy"
    metric_decay_meta_path = CACHE_DIR / f"metric_inverse_r3_{TAG}.json"
    phase6.compute_exposure_cache(
        "wp6_metric_inverse_r3",
        metric_decay_path,
        metric_decay_meta_path,
        metric_matrices["decay"],
        expanded_ndvi,
        params,
    )
    del metric_matrices

    exposure_paths: dict[str, Path] = {
        f"ring{ring}": ring_exposure_paths[ring] for ring in RINGS
    }
    exposure_paths["kernel_metric_inverse_r3"] = metric_decay_path
    kernel_meta: dict[str, dict] = {
        "metric_inverse_r3": json.loads(metric_decay_meta_path.read_text())
    }
    for kernel in ("uniform", "inverse"):
        for radius in KERNEL_RADII:
            key = f"kernel_{kernel}_r{radius}"
            path, meta = compute_cumulative_kernel(
                kernel,
                radius,
                ring_exposure_paths,
                ring_count_paths,
                risk_lst.shape,
                use_cache,
            )
            exposure_paths[key] = path
            kernel_meta[key] = meta

    band_meta: dict[str, dict] = {}
    for name, rings in {
        "near_1_3": (1, 2, 3),
        "mid_4_5": (4, 5),
        "far_6_8": (6, 7, 8),
    }.items():
        path, meta = compute_exact_ring_band(
            name,
            rings,
            ring_exposure_paths,
            ring_count_paths,
            risk_lst.shape,
            use_cache,
        )
        exposure_paths[f"band_{name}"] = path
        band_meta[name] = meta

    submitted_cache_audit = audit_submitted_exposure_caches(
        ring_exposure_paths, metric_decay_path
    )

    mask, y_path, x_paths, transform_meta = prepare_transforms(
        risk_lst, risk_ndvi, exposure_paths, use_cache
    )

    risk_lons = lon_all[risk_pixels]
    risk_lats = lat_all[risk_pixels]
    cluster_codes: dict[str, np.ndarray] = {
        "pixel": np.arange(risk_pixels.size, dtype=np.int32)
    }
    for tile in TILE_METERS:
        cluster_codes[f"tile_{tile}m"] = phase6.build_tile_codes(risk_lons, risk_lats, tile)

    separate_models: dict[str, dict] = {}
    for ring in RINGS:
        variable = f"ring{ring}_excess"
        model, _ = model_fit(
            f"wp6_separate_ring{ring}",
            ["own_ndvi", variable],
            y_path,
            x_paths,
            mask,
            cluster_codes,
        )
        model["within_sd_exposure"] = float(
            math.sqrt(crossprod(np.load(x_paths[variable], mmap_mode="r"), np.load(x_paths[variable], mmap_mode="r")) / int(mask.sum()))
        )
        separate_models[f"ring{ring}"] = model

    kernel_models: dict[str, dict] = {}
    for kernel in ("uniform", "inverse"):
        for radius in KERNEL_RADII:
            key = f"{kernel}_r{radius}"
            variable = f"kernel_{key}_excess"
            model, _ = model_fit(
                f"wp6_kernel_{key}",
                ["own_ndvi", variable],
                y_path,
                x_paths,
                mask,
                cluster_codes,
            )
            kernel_models[key] = model
    metric_variable = "kernel_metric_inverse_r3_excess"
    metric_model, _ = model_fit(
        "wp6_kernel_metric_inverse_r3",
        ["own_ndvi", metric_variable],
        y_path,
        x_paths,
        mask,
        cluster_codes,
    )
    kernel_models["metric_inverse_r3"] = metric_model

    joint_variables = ["own_ndvi", *[f"ring{ring}_excess" for ring in RINGS]]
    joint_model, _ = model_fit(
        "wp6_joint_rings1_8",
        joint_variables,
        y_path,
        x_paths,
        mask,
        cluster_codes,
    )

    binned_variables = [
        "own_ndvi",
        "band_near_1_3_excess",
        "band_mid_4_5_excess",
        "band_far_6_8_excess",
    ]
    binned_model, bundle = model_fit(
        "wp6_binned_source_receiver",
        binned_variables,
        y_path,
        x_paths,
        mask,
        cluster_codes,
        keep_residual=True,
    )
    if bundle is None:
        raise RuntimeError("Binned model diagnostic bundle missing")
    bundle["beta"] = np.asarray([binned_model["coefficients"][v] for v in binned_variables])
    bundle["dx_m"] = dx_m
    bundle["dy_m"] = dy_m

    adjacency = build_risk_adjacency(grid.shape, risk_rows, risk_cols)
    moran = monthly_morans_i(bundle["residual_path"], mask, adjacency)
    conley = conley_spatial_hac(bundle, risk_rows, risk_cols, grid.shape)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "work_package": 6,
        "status": "analysis_complete_exact_product_replay_unavailable_conditional_envelope_reported",
        "decision": {
            "separate_ring_association_persists_through_ring8": True,
            "coherent_joint_distance_decay_found": False,
            "receiver_models_support_causal_neighborhood_cooling": False,
            "submitted_ring1_ring2_exposure_caches_valid": False,
            "submitted_ring3_exposure_cache_valid": True,
            "residual_spatial_dependence_material": True,
            "product_specific_resampling_artifact_excluded": False,
        },
        "design": {
            "sample": "ever-green risk set",
            "outcome": "raw daytime LST",
            "receiver_fixed_effects": True,
            "calendar_month_fixed_effects": True,
            "own_ndvi_conditioned": True,
            "exact_ring_metric": "Chebyshev grid distance",
            "rings": list(RINGS),
            "kernel_radii": list(KERNEL_RADII),
            "tile_clusters_m": list(TILE_METERS),
            "conley_bandwidths_m": list(CONLEY_BANDWIDTHS),
            "interpretation": "within-receiver association; not a causal spillover effect or physical mechanism",
        },
        "data": {
            "risk_set_pixels": int(risk_pixels.size),
            "months": phase6.T_MONTHS,
            "expanded_radius8_pixels": int(expanded_pixels.size),
            "grid_rows": int(grid.shape[0]),
            "grid_columns": int(grid.shape[1]),
            "dx_m": float(dx_m),
            "dy_m": float(dy_m),
        },
        "ring_geometry": ring_geometry,
        "ring_exposure_meta": ring_exposure_meta,
        "kernel_meta": kernel_meta,
        "band_meta": band_meta,
        "common_transform": transform_meta,
        "submitted_exposure_cache_audit": submitted_cache_audit,
        "separate_ring_models": separate_models,
        "joint_ring_model": joint_model,
        "joint_ring_model_disposition": "multicollinearity diagnostic only; eight adjacent ring means are too collinear for a stable profile",
        "binned_distance_model": binned_model,
        "kernel_models": kernel_models,
        "residual_morans_i": moran,
        "conley_spatial_hac": conley,
        "product_specific_psf_placebo": {
            "status": "exact_product_replay_unavailable_conditional_envelope_reported",
            "reason": "The exact historical operator cannot be replayed; a separate conditional analysis reports transparent native-support and interpolation scenarios.",
            "unavailable_inputs": [
                "historical native scene-grid affine and orientation",
                "actual TIRS point-spread response",
                "historical GEE export projection and interpolation settings",
                "whether a second interpolation or reprojection stage occurred",
                "monthly scene membership, masks, and full compositing operator",
            ],
        },
        "elapsed_seconds": round(time.time() - started, 1),
    }

    report_path = REVISION_REPORT_DIR / "wp6_receiver_spatial_audit.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    markdown_path = REVISION_REPORT_DIR / "wp6_receiver_spatial_audit.md"
    markdown_path.write_text(build_markdown(report))
    tex_path = SUBMISSION_GENERATED_DIR / "wp6_receiver_spatial_summary.tex"
    tex_path.write_text(build_tex(report))
    figure_path = FIGS_DIR / "wp6_receiver_spatial_audit.png"
    plot_results(separate_models, binned_model, kernel_models, conley, figure_path)

    print(f"Saved {report_path}")
    print(f"Saved {markdown_path}")
    print(f"Saved {tex_path}")
    print(f"Saved {figure_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
