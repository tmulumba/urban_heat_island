#!/usr/bin/env python3
"""
Phase 6 - Causal interference event study for untreated neighboring pixels.

This script extends Phase 6 beyond receiver-side spillover regressions by asking:
when a Phase 5e source pixel greens, do nearby untreated neighbors cool?

Design:
  - Units are source pixels in the ever-green Phase 5e risk set.
  - Treatment timing is inherited from the Phase 5e extensive-greening design.
  - Outcome is the inverse-distance weighted mean LST among untreated neighboring
    risk-set pixels within 3 pixels of the source (excluding the source itself).
  - Treated sources are restricted to be "local-first": no neighboring source
    pixel within 3 pixels can have adopted prior to the source's own adoption.
  - Controls are not-yet-treated future-treated sources that are locally
    unexposed at baseline and at each event time.

Outputs:
  - reports/phase6_interference_event_study_report_<tag>.json
  - reports/Figs/phase6_interference_event_study_<tag>.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).parent.parent / "reports" / "cache" / "matplotlib"),
)

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp


REPO_DIR = Path(__file__).parent.parent
DATA_DIR = REPO_DIR / "data" / "analysis"
COORDS_FILE = DATA_DIR / "coordinates.parquet"

REPORT_DIR = REPO_DIR / "reports"
FIGS_DIR = REPORT_DIR / "Figs"
PHASE5E_CACHE_DIR = REPORT_DIR / "cache" / "phase5e"
CACHE_DIR_DEFAULT = REPORT_DIR / "cache" / "phase6"

START_YEAR = 2013
START_MONTH = 4
END_YEAR = 2024
END_MONTH = 12
START_TIME_IDX = START_YEAR * 12 + START_MONTH
END_TIME_IDX = END_YEAR * 12 + END_MONTH
T_MONTHS = END_TIME_IDX - START_TIME_IDX + 1


@dataclass(frozen=True)
class Params:
    ndvi_threshold: float
    min_green_months: int
    smooth_type: str
    smooth_window: int
    pre_window: int
    pre_max_above: int
    k_pre: int
    k_post: int
    min_treated_per_cohort: int
    max_radius: int
    control_below: str
    control_match_pre: bool
    controls_future_treated_only: bool
    treatment_times_tag: str
    tag: str
    cache_dir: str
    use_cache: bool


def parse_args() -> Params:
    p = argparse.ArgumentParser(description="Phase 6: causal interference event study on untreated neighbors")
    p.add_argument("--ndvi-threshold", type=float, default=0.2)
    p.add_argument("--min-green-months", type=int, default=3)
    p.add_argument("--smooth-type", type=str, default="centered_mean", choices=["none", "trailing_mean", "centered_mean"])
    p.add_argument("--smooth-window", type=int, default=3)
    p.add_argument("--pre-window", type=int, default=12)
    p.add_argument("--pre-max-above", type=int, default=0)
    p.add_argument("--k-pre", type=int, default=12)
    p.add_argument("--k-post", type=int, default=24)
    p.add_argument("--min-treated-per-cohort", type=int, default=100)
    p.add_argument("--max-radius", type=int, default=3)
    p.add_argument("--control-below", type=str, default="baseline_event", choices=["none", "baseline", "baseline_event"])
    p.add_argument("--no-control-match-pre", action="store_true")
    p.add_argument("--controls-include-never-treated", action="store_true")
    p.add_argument("--treatment-times-tag", type=str, default="final")
    p.add_argument("--tag", type=str, default="final")
    p.add_argument("--cache-dir", type=str, default=str(CACHE_DIR_DEFAULT))
    p.add_argument("--no-cache", action="store_true")
    a = p.parse_args()

    if int(a.smooth_window) < 1:
        raise SystemExit("--smooth-window must be >= 1")
    if int(a.smooth_window) % 2 == 0 and str(a.smooth_type) == "centered_mean":
        raise SystemExit("--smooth-window must be odd for centered_mean")
    if int(a.pre_window) < 0:
        raise SystemExit("--pre-window must be >= 0")
    if int(a.pre_max_above) < 0 or int(a.pre_max_above) > int(a.pre_window):
        raise SystemExit("--pre-max-above must be in [0, pre-window]")
    if int(a.k_pre) < 1 or int(a.k_post) < 1:
        raise SystemExit("--k-pre and --k-post must be >= 1")
    if int(a.min_treated_per_cohort) < 25:
        raise SystemExit("--min-treated-per-cohort should be >= 25")
    if int(a.max_radius) != 3:
        raise SystemExit("This implementation currently supports --max-radius 3 only")

    return Params(
        ndvi_threshold=float(a.ndvi_threshold),
        min_green_months=int(a.min_green_months),
        smooth_type=str(a.smooth_type),
        smooth_window=int(a.smooth_window),
        pre_window=int(a.pre_window),
        pre_max_above=int(a.pre_max_above),
        k_pre=int(a.k_pre),
        k_post=int(a.k_post),
        min_treated_per_cohort=int(a.min_treated_per_cohort),
        max_radius=int(a.max_radius),
        control_below=str(a.control_below),
        control_match_pre=not bool(a.no_control_match_pre),
        controls_future_treated_only=not bool(a.controls_include_never_treated),
        treatment_times_tag=str(a.treatment_times_tag).strip(),
        tag=str(a.tag).strip(),
        cache_dir=str(a.cache_dir),
        use_cache=not bool(a.no_cache),
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def npy_cache_path(cache_dir: Path, stem: str, tag: str) -> Path:
    return cache_dir / f"{stem}_{tag}.npy"


def json_cache_path(cache_dir: Path, stem: str, tag: str) -> Path:
    return cache_dir / f"{stem}_{tag}.json"


def find_riskset_cache_meta(cache_dir: Path, ndvi_threshold: float, min_green_months: int) -> dict:
    metas = sorted(cache_dir.glob("riskset_*.json"))
    for mp in metas:
        meta = json.loads(mp.read_text())
        rs = meta.get("risk_set", {})
        if (
            float(rs.get("ndvi_threshold")) == float(ndvi_threshold)
            and int(rs.get("min_green_months")) == int(min_green_months)
            and rs.get("test_pixels", None) is None
        ):
            return meta
    raise FileNotFoundError(
        f"No matching Phase 5e risk-set cache found in {cache_dir} for ndvi_threshold={ndvi_threshold}, "
        f"min_green_months={min_green_months}."
    )


def load_riskset_matrices(meta: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pixel_ids = np.load(meta["artifacts"]["pixel_ids_path"], mmap_mode="r").astype(np.int64, copy=False)
    ndvi = np.load(meta["artifacts"]["ndvi_path"], mmap_mode="r")
    lst = np.load(meta["artifacts"]["lst_path"], mmap_mode="r")
    if ndvi.shape != (pixel_ids.size, T_MONTHS) or lst.shape != (pixel_ids.size, T_MONTHS):
        raise RuntimeError("Cached Phase 5e matrices have unexpected shapes; rebuild the Phase 5e cache.")
    return pixel_ids, ndvi, lst


def load_treatment_times(tag: str) -> pd.DataFrame:
    p = REPORT_DIR / f"phase5e_treatment_times_extensive_{tag}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"Phase 5e treatment times parquet not found: {p}")
    return pd.read_parquet(p)[["pixel_id", "t0_time_idx"]]


def load_full_coordinates() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    con = duckdb.connect()
    df = con.execute(
        f"SELECT pixel_id, lon, lat FROM read_parquet('{COORDS_FILE}') ORDER BY pixel_id"
    ).fetchdf()
    pixel_id = df["pixel_id"].to_numpy(dtype=np.int64, copy=False)
    lon = df["lon"].to_numpy(dtype=np.float64, copy=False)
    lat = df["lat"].to_numpy(dtype=np.float64, copy=False)
    return pixel_id, lon, lat


def build_grid_index(
    pixel_id: np.ndarray, lon: np.ndarray, lat: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lon_vals = np.sort(np.unique(lon))
    lat_vals = np.sort(np.unique(lat))
    cols = np.searchsorted(lon_vals, lon).astype(np.int32, copy=False)
    rows = np.searchsorted(lat_vals, lat).astype(np.int32, copy=False)

    n_rows = int(lat_vals.size)
    n_cols = int(lon_vals.size)
    grid = np.full((n_rows, n_cols), -1, dtype=np.int32)
    grid[rows, cols] = pixel_id.astype(np.int32, copy=False)

    max_pid = int(pixel_id.max())
    row_by_pid = np.full(max_pid + 1, -1, dtype=np.int32)
    col_by_pid = np.full(max_pid + 1, -1, dtype=np.int32)
    row_by_pid[pixel_id] = rows
    col_by_pid[pixel_id] = cols
    return lon_vals, lat_vals, grid, row_by_pid, col_by_pid


def build_source_receiver_weights(
    grid: np.ndarray,
    row_by_pid: np.ndarray,
    col_by_pid: np.ndarray,
    risk_pixels: np.ndarray,
    max_radius: int,
    dx_m: float,
    dy_m: float,
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    risk_idx_by_pid = np.full(int(row_by_pid.size), -1, dtype=np.int32)
    risk_idx_by_pid[risk_pixels] = np.arange(risk_pixels.size, dtype=np.int32)

    src_rows = row_by_pid[risk_pixels]
    src_cols = col_by_pid[risk_pixels]
    n_src = int(risk_pixels.size)
    n_rows, n_cols = grid.shape

    rows_all: list[np.ndarray] = []
    cols_all: list[np.ndarray] = []
    data_decay: list[np.ndarray] = []

    for dr in range(-max_radius, max_radius + 1):
        for dc in range(-max_radius, max_radius + 1):
            if dr == 0 and dc == 0:
                continue
            if max(abs(dr), abs(dc)) > max_radius:
                continue

            valid = (
                (src_rows + dr >= 0)
                & (src_rows + dr < n_rows)
                & (src_cols + dc >= 0)
                & (src_cols + dc < n_cols)
            )
            if not np.any(valid):
                continue

            base_idx = np.flatnonzero(valid).astype(np.int32, copy=False)
            nbr_pid = grid[src_rows[valid] + dr, src_cols[valid] + dc]
            present = nbr_pid >= 0
            if not np.any(present):
                continue

            rows = base_idx[present]
            nbr_pid = nbr_pid[present].astype(np.int64, copy=False)
            cols = risk_idx_by_pid[nbr_pid]
            in_risk = cols >= 0
            if not np.any(in_risk):
                continue

            rows = rows[in_risk]
            cols = cols[in_risk]
            rows_all.append(rows)
            cols_all.append(cols)

            dist = math.sqrt((dx_m * dc) ** 2 + (dy_m * dr) ** 2)
            data_decay.append(np.full(rows.size, 1.0 / dist, dtype=np.float32))

    rows = np.concatenate(rows_all) if rows_all else np.empty(0, dtype=np.int32)
    cols = np.concatenate(cols_all) if cols_all else np.empty(0, dtype=np.int32)
    data = np.concatenate(data_decay) if data_decay else np.empty(0, dtype=np.float32)
    W_decay = sp.csr_matrix((data, (rows, cols)), shape=(n_src, n_src), dtype=np.float32)
    W_presence = sp.csr_matrix((np.ones(rows.size, dtype=np.float32), (rows, cols)), shape=(n_src, n_src), dtype=np.float32)
    return W_decay, W_presence


def trailing_mean(arr: np.ndarray, window: int) -> np.ndarray:
    if window == 1:
        return arr.copy()

    filled = np.where(np.isnan(arr), 0.0, arr).astype(np.float32, copy=False)
    valid = (~np.isnan(arr)).astype(np.int16, copy=False)

    cs = np.cumsum(filled, axis=1, dtype=np.float64)
    cc = np.cumsum(valid, axis=1, dtype=np.int32)

    cs = np.concatenate([np.zeros((arr.shape[0], 1), dtype=np.float64), cs], axis=1)
    cc = np.concatenate([np.zeros((arr.shape[0], 1), dtype=np.int32), cc], axis=1)

    sum_w = cs[:, window:] - cs[:, :-window]
    cnt_w = cc[:, window:] - cc[:, :-window]
    out = np.full_like(arr, np.nan, dtype=np.float32)

    ok = cnt_w == window
    out[:, window - 1 :] = np.where(ok, (sum_w / window).astype(np.float32), np.nan)
    return out


def centered_mean(arr: np.ndarray, window: int) -> np.ndarray:
    if window == 1:
        return arr.copy()
    half = window // 2
    trail = trailing_mean(arr, window)
    out = np.full_like(arr, np.nan, dtype=np.float32)
    out[:, half:-half] = trail[:, window - 1 :][:, : arr.shape[1] - window + 1]
    return out


def compute_smoothed_ndvi(ndvi: np.ndarray, smooth_type: str, smooth_window: int) -> np.ndarray:
    if smooth_type == "none":
        return ndvi
    if smooth_type == "trailing_mean":
        return trailing_mean(ndvi, smooth_window)
    if smooth_type == "centered_mean":
        return centered_mean(ndvi, smooth_window)
    raise ValueError(f"Unknown smooth_type: {smooth_type}")


def compute_neighbor_outcome_cache(
    outcome_path: Path,
    untreated_count_path: Path,
    treated_neighbor_count_path: Path,
    meta_path: Path,
    W_decay: sp.csr_matrix,
    W_presence: sp.csr_matrix,
    lst: np.ndarray,
    t0_idx: np.ndarray,
    use_cache: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if use_cache and outcome_path.exists() and untreated_count_path.exists() and treated_neighbor_count_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if int(meta.get("n_sources", -1)) == int(W_decay.shape[0]) and int(meta.get("t_months", -1)) == T_MONTHS:
            print(f"  Reusing interference outcome cache: {outcome_path.name}")
            return (
                np.load(outcome_path, mmap_mode="r"),
                np.load(untreated_count_path, mmap_mode="r"),
                np.load(treated_neighbor_count_path, mmap_mode="r"),
            )

    print("\n[Phase 6b] Computing untreated-neighbor outcome cache...")
    t_start = time.time()
    outcome = np.lib.format.open_memmap(outcome_path, mode="w+", dtype=np.float32, shape=(W_decay.shape[0], T_MONTHS))
    untreated_count = np.lib.format.open_memmap(
        untreated_count_path, mode="w+", dtype=np.uint8, shape=(W_presence.shape[0], T_MONTHS)
    )
    treated_neighbor_count = np.lib.format.open_memmap(
        treated_neighbor_count_path, mode="w+", dtype=np.uint8, shape=(W_presence.shape[0], T_MONTHS)
    )
    outcome[:] = np.nan
    untreated_count[:] = 0
    treated_neighbor_count[:] = 0

    for t in range(T_MONTHS):
        untreated = ((t0_idx < 0) | (t0_idx > t)).astype(np.float32, copy=False)
        valid_untreated = untreated * (~np.isnan(lst[:, t])).astype(np.float32, copy=False)
        filled = np.where(valid_untreated > 0, lst[:, t], 0.0).astype(np.float32, copy=False)

        numer = W_decay @ filled
        denom = W_decay @ valid_untreated
        outcome[:, t] = np.divide(
            numer,
            denom,
            out=np.full(W_decay.shape[0], np.nan, dtype=np.float32),
            where=np.asarray(denom) > 0,
        ).astype(np.float32, copy=False)

        untreated_count[:, t] = np.minimum(
            np.asarray(W_presence @ valid_untreated).reshape(-1).astype(np.int32, copy=False),
            255,
        ).astype(np.uint8, copy=False)

        treated_mask = ((t0_idx >= 0) & (t0_idx <= t)).astype(np.float32, copy=False)
        treated_neighbor_count[:, t] = np.minimum(
            np.asarray(W_presence @ treated_mask).reshape(-1).astype(np.int32, copy=False),
            255,
        ).astype(np.uint8, copy=False)

        if (t + 1) % 24 == 0 or t == T_MONTHS - 1:
            print(f"    ... months completed: {t + 1}/{T_MONTHS}")

    outcome.flush()
    untreated_count.flush()
    treated_neighbor_count.flush()
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "outcome_path": str(outcome_path),
        "untreated_count_path": str(untreated_count_path),
        "treated_neighbor_count_path": str(treated_neighbor_count_path),
        "n_sources": int(W_decay.shape[0]),
        "t_months": int(T_MONTHS),
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"  Interference cache ready in {time.time() - t_start:.1f}s")
    return (
        np.load(outcome_path, mmap_mode="r"),
        np.load(untreated_count_path, mmap_mode="r"),
        np.load(treated_neighbor_count_path, mmap_mode="r"),
    )


def plot_event_study(k_vals: np.ndarray, beta: np.ndarray, se: np.ndarray, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    ax.errorbar(
        k_vals,
        beta,
        yerr=1.96 * se,
        fmt="o-",
        color="#1565C0",
        ecolor="#90CAF9",
        linewidth=1.6,
        elinewidth=1.2,
        capsize=3,
        markersize=4.5,
    )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
    ax.axvline(-0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("Event time k (months relative to source adoption)")
    ax.set_ylabel("ATT on untreated-neighbor LST (deg C)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def extract_point(k_vals: np.ndarray, beta: np.ndarray, se: np.ndarray, k: int) -> dict[str, float] | None:
    hit = np.where(k_vals == k)[0]
    if hit.size == 0:
        return None
    i = int(hit[0])
    return {"k": int(k), "beta": float(beta[i]), "se": float(se[i])}


def window_mean(k_vals: np.ndarray, beta: np.ndarray, k_lo: int, k_hi: int) -> dict[str, float] | None:
    mask = (k_vals >= k_lo) & (k_vals <= k_hi) & np.isfinite(beta)
    if not np.any(mask):
        return None
    return {
        "k_lo": int(k_lo),
        "k_hi": int(k_hi),
        "mean_beta": float(np.mean(beta[mask])),
        "n_k": int(np.sum(mask)),
    }


def summarize_array(x: np.ndarray) -> dict[str, float]:
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p25": float(np.quantile(arr, 0.25)),
        "p75": float(np.quantile(arr, 0.75)),
    }


def main() -> int:
    params = parse_args()
    ensure_dir(REPORT_DIR)
    ensure_dir(FIGS_DIR)
    ensure_dir(Path(params.cache_dir))

    print("[Phase 6b] Causal interference event study")
    print("=" * 70)
    for k, v in asdict(params).items():
        print(f"  - {k}: {v}")

    risk_meta = find_riskset_cache_meta(PHASE5E_CACHE_DIR, params.ndvi_threshold, params.min_green_months)
    pixel_ids, ndvi, lst = load_riskset_matrices(risk_meta)
    print(f"\nRisk-set pixels: {pixel_ids.size:,}")

    tt = load_treatment_times(params.treatment_times_tag)
    t0_lookup = np.full(int(pixel_ids.max()) + 1, -1, dtype=np.int32)
    tt_pid = tt["pixel_id"].to_numpy(dtype=np.int64, copy=False)
    tt_t0_abs = tt["t0_time_idx"].to_numpy(dtype=np.int64, copy=False)
    t0_lookup[tt_pid] = np.where(tt_t0_abs >= 0, tt_t0_abs - START_TIME_IDX, -1).astype(np.int32, copy=False)
    t0_idx = t0_lookup[pixel_ids]
    treated_any = int(np.sum(t0_idx >= 0))
    print(f"Treated source pixels (any adoption): {treated_any:,}")

    ndvi_s = compute_smoothed_ndvi(ndvi, params.smooth_type, params.smooth_window)
    above = (ndvi_s > params.ndvi_threshold) & (~np.isnan(ndvi_s))

    coords_pid, lon_all, lat_all = load_full_coordinates()
    lon_vals, lat_vals, grid, row_by_pid, col_by_pid = build_grid_index(coords_pid, lon_all, lat_all)
    dx_m = 111_320.0 * math.cos(math.radians(float((lat_vals.min() + lat_vals.max()) / 2.0))) * float(np.median(np.diff(lon_vals)))
    dy_m = 111_320.0 * float(np.median(np.diff(lat_vals)))
    print(f"Grid: {grid.shape[0]:,} rows x {grid.shape[1]:,} cols")
    print(f"Spacing: {dx_m:.1f}m x {dy_m:.1f}m")

    W_decay, W_presence = build_source_receiver_weights(grid, row_by_pid, col_by_pid, pixel_ids, params.max_radius, dx_m, dy_m)
    print(f"Source->receiver decay nnz: {W_decay.nnz:,}")

    cache_dir = Path(params.cache_dir)
    outcome_path = npy_cache_path(cache_dir, "interference_outcome_decay", params.tag)
    untreated_count_path = npy_cache_path(cache_dir, "interference_untreated_receiver_count", params.tag)
    treated_neighbor_count_path = npy_cache_path(cache_dir, "interference_treated_neighbor_count", params.tag)
    meta_path = json_cache_path(cache_dir, "interference_outcome_decay", params.tag)
    neighbor_outcome, untreated_count, treated_neighbor_count = compute_neighbor_outcome_cache(
        outcome_path=outcome_path,
        untreated_count_path=untreated_count_path,
        treated_neighbor_count_path=treated_neighbor_count_path,
        meta_path=meta_path,
        W_decay=W_decay,
        W_presence=W_presence,
        lst=lst,
        t0_idx=t0_idx,
        use_cache=params.use_cache,
    )

    min_g = params.k_pre
    max_g = (T_MONTHS - 1) - params.k_post
    supported = (t0_idx >= 0) & (t0_idx >= min_g) & (t0_idx <= max_g)

    prior_neighbor_treated = np.zeros(pixel_ids.size, dtype=bool)
    supported_idx = np.flatnonzero(supported).astype(np.int32, copy=False)
    if supported_idx.size > 0:
        prior_t = t0_idx[supported_idx] - 1
        prior_neighbor_treated[supported_idx] = treated_neighbor_count[supported_idx, prior_t] > 0
    local_first_supported = supported & (~prior_neighbor_treated)

    print(f"Treated with event-window support: {int(np.sum(supported)):,}")
    print(f"Local-first treated with support: {int(np.sum(local_first_supported)):,}")

    k_vals_full = np.arange(-params.k_pre, params.k_post + 1, dtype=np.int32)
    l = int(k_vals_full.size)
    num = np.zeros(l, dtype=np.float64)
    den = np.zeros(l, dtype=np.float64)
    var_acc = np.zeros(l, dtype=np.float64)

    cohorts = np.unique(t0_idx[local_first_supported])
    cohorts = cohorts[cohorts >= 0]
    print(f"Cohorts with support after local-first restriction: {cohorts.size}")

    used_cohorts = 0
    treated_units_total = 0
    treated_used_parts: list[np.ndarray] = []
    cohort_summaries: list[dict] = []

    for g in cohorts.tolist():
        window_start = int(g - params.k_pre)
        window_end = int(g + params.k_post)
        baseline_idx = int(g - 1)
        baseline_pos = baseline_idx - window_start
        cutoffs = (g + k_vals_full).astype(np.int32, copy=False)

        treated_idx = np.where(local_first_supported & (t0_idx == g))[0]
        treated_raw = int(treated_idx.size)
        if treated_raw < params.min_treated_per_cohort:
            continue

        finite_baseline_t = np.isfinite(neighbor_outcome[treated_idx, baseline_idx])
        treated_idx = treated_idx[finite_baseline_t]
        treated_kept = int(treated_idx.size)
        if treated_kept < params.min_treated_per_cohort:
            continue

        if params.controls_future_treated_only:
            control_pool_mask = (t0_idx > baseline_idx) & (t0_idx != g)
        else:
            control_pool_mask = ((t0_idx < 0) | (t0_idx > baseline_idx)) & (t0_idx != g)
        control_pool = np.where(control_pool_mask)[0]

        if params.control_match_pre and params.pre_window > 0:
            pre_start = int(g - params.pre_window)
            pre_cnt = above[control_pool, pre_start:g].sum(axis=1)
            control_pool = control_pool[pre_cnt <= params.pre_max_above]

        if params.control_below == "baseline":
            control_pool = control_pool[~above[control_pool, baseline_idx]]
        elif params.control_below == "baseline_event":
            control_pool = control_pool[(~above[control_pool, baseline_idx]) & (~above[control_pool, g])]

        control_pool = control_pool[treated_neighbor_count[control_pool, baseline_idx] == 0]
        control_pool = control_pool[np.isfinite(neighbor_outcome[control_pool, baseline_idx])]
        if control_pool.size == 0:
            continue

        y_t = neighbor_outcome[treated_idx, window_start : window_end + 1].astype(np.float64, copy=False)
        b_t = y_t[:, baseline_pos]
        d_t = y_t - b_t[:, None]

        m_t = np.nanmean(d_t, axis=0)
        v_t = np.nanvar(d_t, axis=0, ddof=1)
        n_t = np.sum(~np.isnan(d_t), axis=0).astype(np.float64)
        var_mean_t = np.where(n_t > 1, v_t / n_t, np.nan)

        y_c = neighbor_outcome[control_pool, window_start : window_end + 1].astype(np.float64, copy=False)
        b_c = y_c[:, baseline_pos]
        d_c = y_c - b_c[:, None]

        t0_pool = t0_idx[control_pool].astype(np.int32, copy=False)
        locally_unexposed = treated_neighbor_count[np.ix_(control_pool, cutoffs)] == 0
        if params.controls_future_treated_only:
            eligible = (t0_pool[:, None] > cutoffs[None, :]) & locally_unexposed
        else:
            eligible = ((t0_pool[:, None] < 0) | (t0_pool[:, None] > cutoffs[None, :])) & locally_unexposed

        valid_c = eligible & np.isfinite(d_c)
        n_c = valid_c.sum(axis=0).astype(np.float64)
        x = np.where(valid_c, d_c, 0.0)
        s = x.sum(axis=0, dtype=np.float64)
        ss = np.sum(x * x, axis=0, dtype=np.float64)
        m_c = np.divide(s, n_c, out=np.full_like(s, np.nan, dtype=np.float64), where=n_c > 0)
        v_num = np.full_like(s, np.nan, dtype=np.float64)
        ok_v = n_c > 1
        v_num[ok_v] = ss[ok_v] - (s[ok_v] * s[ok_v]) / n_c[ok_v]
        v_c = np.divide(v_num, n_c - 1.0, out=np.full_like(s, np.nan, dtype=np.float64), where=ok_v)
        var_mean_c = np.divide(v_c, n_c, out=np.full_like(s, np.nan, dtype=np.float64), where=n_c > 1)

        att = m_t - m_c
        se2 = var_mean_t + var_mean_c
        valid = np.isfinite(att) & np.isfinite(se2) & (n_t > 0)
        num[valid] += n_t[valid] * att[valid]
        den[valid] += n_t[valid]
        var_acc[valid] += (n_t[valid] ** 2) * se2[valid]

        used_cohorts += 1
        treated_units_total += treated_kept
        treated_used_parts.append(treated_idx.astype(np.int32, copy=False))
        cohort_summaries.append(
            {
                "cohort_t0": int(g),
                "treated_raw": treated_raw,
                "treated_kept": treated_kept,
                "controls_pool_baseline": int(control_pool.size),
            }
        )

    if used_cohorts == 0:
        raise RuntimeError(
            "No cohorts met the interference event-study restrictions. "
            "Try lowering --min-treated-per-cohort."
        )

    beta = np.divide(num, den, out=np.full_like(num, np.nan, dtype=np.float64), where=den > 0)
    se = np.divide(np.sqrt(var_acc), den, out=np.full_like(den, np.nan, dtype=np.float64), where=den > 0)
    ref_idx = int(np.where(k_vals_full == -1)[0][0])
    beta[ref_idx] = 0.0
    se[ref_idx] = 0.0

    treated_used_idx = np.concatenate(treated_used_parts) if treated_used_parts else np.empty(0, dtype=np.int32)
    baseline_counts = untreated_count[treated_used_idx, t0_idx[treated_used_idx] - 1].astype(np.float64, copy=False)
    k0_counts = untreated_count[treated_used_idx, t0_idx[treated_used_idx]].astype(np.float64, copy=False)
    k12_mask = (t0_idx[treated_used_idx] + 12) < T_MONTHS
    k12_counts = untreated_count[treated_used_idx[k12_mask], t0_idx[treated_used_idx[k12_mask]] + 12].astype(
        np.float64, copy=False
    )

    lead_mask = (k_vals_full < 0) & (k_vals_full != -1) & np.isfinite(beta)
    if np.any(lead_mask):
        lead_abs = np.abs(beta[lead_mask])
        lead_k = k_vals_full[lead_mask]
        j = int(np.argmax(lead_abs))
        max_lead = {"k": int(lead_k[j]), "beta": float(beta[lead_mask][j]), "abs_beta": float(lead_abs[j])}
    else:
        max_lead = None

    fig_path = FIGS_DIR / f"phase6_interference_event_study_{params.tag}.png"
    plot_event_study(
        k_vals=k_vals_full[k_vals_full != -1],
        beta=beta[k_vals_full != -1],
        se=se[k_vals_full != -1],
        out_path=fig_path,
        title=(
            "Phase 6b Causal Interference: untreated-neighbor cooling around source adoption\n"
            "Outcome = inverse-distance mean LST of untreated neighbors within 3 pixels"
        ),
    )

    report = {
        "step": "phase6_interference_event_study",
        "design": {
            "source_treatment": {
                "definition": "Phase 5e extensive greening timing",
                "treatment_times_tag": params.treatment_times_tag,
                "local_first_required": True,
            },
            "outcome": {
                "name": "untreated_neighbor_lst_decay",
                "definition": "inverse-distance weighted mean LST among untreated risk-set neighbors within 3 pixels",
                "max_radius": params.max_radius,
            },
            "risk_set": {
                "type": "ever_green",
                "ndvi_threshold": params.ndvi_threshold,
                "min_green_months": params.min_green_months,
            },
            "controls": {
                "type": "not_yet_treated",
                "future_treated_only": params.controls_future_treated_only,
                "control_below": params.control_below,
                "control_match_pre": params.control_match_pre,
                "pre_window": params.pre_window,
                "pre_max_above": params.pre_max_above,
                "local_unexposed_required": True,
            },
            "event_window": {"k_pre": params.k_pre, "k_post": params.k_post, "reference_k": -1},
            "ndvi_smoothing_for_control_filters": {
                "smooth_type": params.smooth_type,
                "smooth_window": params.smooth_window,
            },
        },
        "data": {
            "risk_pixels": int(pixel_ids.size),
            "treated_any": treated_any,
            "treated_supported": int(np.sum(supported)),
            "treated_local_first_supported": int(np.sum(local_first_supported)),
            "cohorts_supported_local_first": int(cohorts.size),
            "cohorts_used": int(used_cohorts),
            "treated_units_used_total": int(treated_units_total),
            "static_neighbor_count_summary": summarize_array(np.asarray(W_presence @ np.ones(pixel_ids.size, dtype=np.float32))),
            "treated_used_baseline_untreated_receivers": summarize_array(baseline_counts),
            "treated_used_k0_untreated_receivers": summarize_array(k0_counts),
            "treated_used_k12_untreated_receivers": summarize_array(k12_counts),
            "cohort_summaries": cohort_summaries,
        },
        "results": {
            "k": [int(x) for x in k_vals_full.tolist()],
            "beta": [None if not np.isfinite(x) else float(x) for x in beta.tolist()],
            "se": [None if not np.isfinite(x) else float(x) for x in se.tolist()],
            "points": {
                "k0": extract_point(k_vals_full, beta, se, 0),
                "k12": extract_point(k_vals_full, beta, se, 12),
                "k24": extract_point(k_vals_full, beta, se, 24),
                "max_lead_abs": max_lead,
            },
            "windows": {
                "post_0_3": window_mean(k_vals_full, beta, 0, 3),
                "post_12_24": window_mean(k_vals_full, beta, 12, 24),
            },
        },
        "artifacts": {
            "figure_path": str(fig_path),
            "outcome_cache_path": str(outcome_path),
            "untreated_count_cache_path": str(untreated_count_path),
            "treated_neighbor_count_cache_path": str(treated_neighbor_count_path),
        },
    }
    report_path = REPORT_DIR / f"phase6_interference_event_study_report_{params.tag}.json"
    report_path.write_text(json.dumps(report, indent=2))

    print(f"\nUsed cohorts: {used_cohorts}")
    print(f"Treated units used: {treated_units_total:,}")
    print(f"Saved figure: {fig_path}")
    print(f"Saved report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
