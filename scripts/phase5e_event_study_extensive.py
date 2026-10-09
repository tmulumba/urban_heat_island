#!/usr/bin/env python3
"""
Phase 5e - Causal Event Study / DiD of Extensive Greening Interventions (Planned -> Executed)

Goal (causal, extensive):
    Estimate the LST impact of a discrete greening intervention defined as the
    first *sustained* transition into a "green" regime (NDVI > threshold) for a
    persistence window M months.

Design choices implemented here:
  - Eligibility ("risk set"): ever-green pixels (>= MIN_GREEN_MONTHS with NDVI > NDVI_THRESHOLD)
  - Treatment timing t0: first sustained run where smoothed NDVI > threshold for M consecutive months
  - Event window: k in [-K_PRE, +K_POST], with reference k = -1 (one month pre t0)
  - Controls (default): not-yet-treated pixels in the same risk set at each event time k
        (t0 is NULL OR t0 > g + k), with the additional requirement that controls are untreated at baseline (g-1).
    Optional alternative: "cohort_stable" controls where t0 is NULL OR t0 > g + K_POST.

Outputs:
  - reports/phase5e_event_study_extensive_report.json
  - reports/Figs/phase5e_event_study_extensive.png
  - reports/phase5e_treatment_times_extensive.parquet (pixel_id -> t0)

Notes:
  - This script is designed to be parameterized (threshold, smoothing, persistence, windows).
  - Standard errors are computed using a simple difference-in-means variance formula within
    each cohort and then combined across cohorts with treated-count weights (covariances across
    cohorts are ignored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

# Ensure Matplotlib cache is writable/persistent in this repo (avoids per-run temp caches).
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).parent.parent / "reports" / "cache" / "matplotlib"),
)

try:
    import duckdb
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit(
        "Missing dependencies. Install: pip install duckdb numpy pandas pyarrow matplotlib"
    ) from exc


DATA_DIR = Path(__file__).parent.parent / "data" / "analysis"
PANEL_FILE = DATA_DIR / "panel_enriched.parquet"
REPORT_DIR = Path(__file__).parent.parent / "reports"
FIGS_DIR = REPORT_DIR / "Figs"

# Panel start/end (Apr 2013 .. Dec 2024)
START_YEAR = 2013
START_MONTH = 4
END_YEAR = 2024
END_MONTH = 12

START_TIME_IDX = START_YEAR * 12 + START_MONTH
END_TIME_IDX = END_YEAR * 12 + END_MONTH
T_MONTHS = END_TIME_IDX - START_TIME_IDX + 1  # 141


@dataclass(frozen=True)
class Phase5eParams:
    ndvi_threshold: float
    min_green_months: int
    smooth_type: str
    smooth_window: int
    outcome: str
    baseline_type: str
    control_weighting: str
    cem_bins: int
    cem_features: tuple[str, ...]
    match_min_pre_obs: int
    persistence_m: int
    pre_window: int
    pre_max_above: int
    treated_reversal: str
    k_pre: int
    k_post: int
    control_type: str
    control_below: str
    control_match_pre: bool
    controls_future_treated_only: bool
    min_treated_per_cohort: int
    max_controls_per_cohort: int | None
    seed: int
    test_pixels: int | None
    threads: int
    tag: str
    cache_dir: str
    use_cache: bool


def parse_args() -> Phase5eParams:
    p = argparse.ArgumentParser(description="Phase 5e: extensive greening event study")
    p.add_argument("--ndvi-threshold", type=float, default=0.2)
    p.add_argument("--min-green-months", type=int, default=3)
    p.add_argument(
        "--smooth-type",
        type=str,
        default="centered_mean",
        choices=["none", "trailing_mean", "centered_mean"],
    )
    p.add_argument("--smooth-window", type=int, default=3)
    p.add_argument(
        "--outcome",
        type=str,
        default="lst",
        choices=["lst", "lst_anom_pixel_moy", "lst_diff12"],
        help="Outcome series: LST levels, pixel month-of-year anomaly, or 12-month differenced LST.",
    )
    p.add_argument(
        "--baseline-type",
        type=str,
        default="k_-1",
        choices=["k_-1", "mean_pre"],
        help="Baseline for within-unit deltas: k=-1 month or mean over pre window (k=-K_PRE..-1).",
    )
    p.add_argument(
        "--control-weighting",
        type=str,
        default="none",
        choices=["none", "cem"],
        help="Optional control reweighting using pre-period features (e.g., to reduce pre-trends).",
    )
    p.add_argument(
        "--cem-bins",
        type=int,
        default=5,
        help="Number of bins per feature for coarsened exact matching (CEM).",
    )
    p.add_argument(
        "--cem-features",
        type=str,
        default="lst_slope,lst_amp,ndvi_mean,ndvi_slope",
        help="Comma-separated pre-period features used for CEM control reweighting.",
    )
    p.add_argument(
        "--match-min-pre-obs",
        type=int,
        default=None,
        help="Minimum non-missing observations in the pre-window to compute match features (default: K_PRE).",
    )
    p.add_argument("--persistence-m", type=int, default=12)
    p.add_argument(
        "--pre-window",
        type=int,
        default=12,
        help="Require treatment to follow a mostly-non-green pre-period of this length (0 disables).",
    )
    p.add_argument(
        "--pre-max-above",
        type=int,
        default=0,
        help="Max number of months above threshold allowed in the pre-window (only used if --pre-window>0).",
    )
    p.add_argument("--k-pre", type=int, default=12)
    p.add_argument("--k-post", type=int, default=24)
    p.add_argument(
        "--treated-reversal",
        type=str,
        default="none",
        choices=["none", "stable_post", "censor_after_drop"],
        help=(
            "Handle post-adoption NDVI reversals (dropping below threshold): "
            "none (default), stable_post (keep treated pixels that remain above threshold through the post window), "
            "or censor_after_drop (censor treated outcomes from the first post-adoption month below threshold)."
        ),
    )
    p.add_argument(
        "--control-type",
        type=str,
        default="not_yet_treated",
        choices=["not_yet_treated", "cohort_stable"],
        help="Control definition for staggered adoption (default: not_yet_treated).",
    )
    p.add_argument(
        "--control-below",
        type=str,
        default="baseline_event",
        choices=["none", "baseline", "baseline_event", "full_window"],
        help="Additional restriction: controls must be below threshold at baseline/event/window (on smoothed NDVI).",
    )
    p.add_argument(
        "--no-control-match-pre",
        action="store_true",
        help="Do not restrict controls to satisfy the same pre-window condition at cohort time g.",
    )
    p.add_argument(
        "--controls-include-never-treated",
        action="store_true",
        help="Include never-treated units as controls (default: future-treated controls only).",
    )
    # Backwards-compatible alias (deprecated; future-treated controls are the default).
    p.add_argument("--controls-future-treated-only", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--min-treated-per-cohort", type=int, default=200)
    p.add_argument("--max-controls-per-cohort", type=int, default=None)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--test-pixels", type=int, default=None)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--tag", type=str, default="")
    p.add_argument("--cache-dir", type=str, default=str(REPORT_DIR / "cache" / "phase5e"))
    p.add_argument("--no-cache", action="store_true", help="Disable on-disk cache for risk set + matrices")
    a = p.parse_args()

    if a.smooth_window < 1:
        raise SystemExit("--smooth-window must be >= 1")
    if a.smooth_type == "centered_mean" and (a.smooth_window % 2 == 0):
        raise SystemExit("--smooth-window must be odd for --smooth-type centered_mean")
    if a.persistence_m < 1:
        raise SystemExit("--persistence-m must be >= 1")
    if a.pre_window < 0:
        raise SystemExit("--pre-window must be >= 0")
    if a.pre_window > 0 and (a.pre_max_above < 0 or a.pre_max_above > a.pre_window):
        raise SystemExit("--pre-max-above must be in [0, pre-window]")
    if a.k_pre < 1 or a.k_post < 1:
        raise SystemExit("--k-pre and --k-post must be >= 1")

    cem_features = tuple([s.strip() for s in str(a.cem_features).split(",") if s.strip()])
    allowed_features = {"lst_slope", "lst_amp", "ndvi_mean", "ndvi_slope"}
    bad = sorted(set(cem_features) - allowed_features)
    if bad:
        raise SystemExit(f"Unknown --cem-features: {bad}. Allowed: {sorted(allowed_features)}")

    match_min_pre_obs = int(a.match_min_pre_obs) if a.match_min_pre_obs else int(a.k_pre)
    if match_min_pre_obs < 2:
        raise SystemExit("--match-min-pre-obs must be >= 2")
    if match_min_pre_obs > int(a.k_pre):
        raise SystemExit("--match-min-pre-obs must be <= K_PRE")

    if str(a.control_weighting) == "cem":
        if int(a.cem_bins) < 2:
            raise SystemExit("--cem-bins must be >= 2")
        if len(cem_features) == 0:
            raise SystemExit("--cem-features must include at least one feature when --control-weighting cem")

    return Phase5eParams(
        ndvi_threshold=float(a.ndvi_threshold),
        min_green_months=int(a.min_green_months),
        smooth_type=str(a.smooth_type),
        smooth_window=int(a.smooth_window),
        outcome=str(a.outcome),
        baseline_type=str(a.baseline_type),
        control_weighting=str(a.control_weighting),
        cem_bins=int(a.cem_bins),
        cem_features=cem_features,
        match_min_pre_obs=match_min_pre_obs,
        persistence_m=int(a.persistence_m),
        pre_window=int(a.pre_window),
        pre_max_above=int(a.pre_max_above),
        treated_reversal=str(a.treated_reversal),
        k_pre=int(a.k_pre),
        k_post=int(a.k_post),
        control_type=str(a.control_type),
        control_below=str(a.control_below),
        control_match_pre=not bool(a.no_control_match_pre),
        controls_future_treated_only=not bool(a.controls_include_never_treated),
        min_treated_per_cohort=int(a.min_treated_per_cohort),
        max_controls_per_cohort=int(a.max_controls_per_cohort) if a.max_controls_per_cohort else None,
        seed=int(a.seed),
        test_pixels=int(a.test_pixels) if a.test_pixels else None,
        threads=int(a.threads),
        tag=str(a.tag).strip(),
        cache_dir=str(a.cache_dir),
        use_cache=not bool(a.no_cache),
    )


def _cache_key_obj(params: Phase5eParams) -> dict:
    st = PANEL_FILE.stat()
    return {
        "panel_file": str(PANEL_FILE.resolve()),
        "panel_mtime": float(st.st_mtime),
        "panel_size": int(st.st_size),
        "start_time_idx": int(START_TIME_IDX),
        "end_time_idx": int(END_TIME_IDX),
        "t_months": int(T_MONTHS),
        "risk_set": {
            "ndvi_threshold": float(params.ndvi_threshold),
            "min_green_months": int(params.min_green_months),
            "test_pixels": int(params.test_pixels) if params.test_pixels else None,
        },
    }


def _cache_key(params: Phase5eParams) -> str:
    obj = _cache_key_obj(params)
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def _cache_paths(params: Phase5eParams) -> dict:
    cache_dir = Path(params.cache_dir)
    key = _cache_key(params)
    prefix = f"riskset_{key}"
    return {
        "key": key,
        "cache_dir": cache_dir,
        "meta": cache_dir / f"{prefix}.json",
        "pixel_ids": cache_dir / f"{prefix}_pixel_ids.npy",
        "ndvi": cache_dir / f"{prefix}_ndvi.npy",
        "lst": cache_dir / f"{prefix}_lst.npy",
    }


def try_load_cached_matrices(params: Phase5eParams) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if not params.use_cache:
        return None

    paths = _cache_paths(params)
    if not (paths["meta"].exists() and paths["pixel_ids"].exists() and paths["ndvi"].exists() and paths["lst"].exists()):
        return None

    # Basic integrity checks
    pixel_ids = np.load(paths["pixel_ids"], mmap_mode="r")
    ndvi = np.load(paths["ndvi"], mmap_mode="r")
    lst = np.load(paths["lst"], mmap_mode="r")

    if pixel_ids.ndim != 1:
        return None
    if ndvi.shape != (pixel_ids.size, T_MONTHS):
        return None
    if lst.shape != (pixel_ids.size, T_MONTHS):
        return None
    if ndvi.dtype != np.float32 or lst.dtype != np.float32:
        return None

    return pixel_ids.astype(np.int64, copy=False), ndvi, lst


def write_cache(params: Phase5eParams, pixel_ids: np.ndarray, ndvi: np.ndarray, lst: np.ndarray) -> None:
    if not params.use_cache:
        return

    paths = _cache_paths(params)
    paths["cache_dir"].mkdir(parents=True, exist_ok=True)

    # Write arrays first; only write meta last so incomplete writes won't be used.
    np.save(paths["pixel_ids"], pixel_ids.astype(np.int64, copy=False), allow_pickle=False)
    np.save(paths["ndvi"], ndvi.astype(np.float32, copy=False), allow_pickle=False)
    np.save(paths["lst"], lst.astype(np.float32, copy=False), allow_pickle=False)

    meta = _cache_key_obj(params)
    meta["cache_key"] = paths["key"]
    meta["artifacts"] = {
        "pixel_ids_path": str(paths["pixel_ids"]),
        "ndvi_path": str(paths["ndvi"]),
        "lst_path": str(paths["lst"]),
    }
    meta["shapes"] = {
        "n_pixels": int(pixel_ids.size),
        "t_months": int(T_MONTHS),
    }
    with open(paths["meta"], "w") as f:
        json.dump(meta, f, indent=2)


def make_ever_green_pixels(con: duckdb.DuckDBPyConnection, params: Phase5eParams) -> np.ndarray:
    order_clause = "ORDER BY pixel_id"
    limit_clause = f"LIMIT {int(params.test_pixels)}" if params.test_pixels else ""

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ever_green_pixels AS
        SELECT pixel_id
        FROM read_parquet('{PANEL_FILE}')
        WHERE ndvi IS NOT NULL
        GROUP BY pixel_id
        HAVING SUM(CASE WHEN ndvi > {params.ndvi_threshold} THEN 1 ELSE 0 END) >= {params.min_green_months}
        {order_clause}
        {limit_clause}
        """
    )

    arr = con.execute("SELECT pixel_id FROM ever_green_pixels ORDER BY pixel_id").fetchnumpy()["pixel_id"]
    return arr.astype(np.int64, copy=False)


def stream_fill_matrices(
    con: duckdb.DuckDBPyConnection, pixel_ids: np.ndarray, batch_size: int = 1_000_000
) -> tuple[np.ndarray, np.ndarray]:
    n_pixels = int(pixel_ids.size)
    ndvi = np.full((n_pixels, T_MONTHS), np.nan, dtype=np.float32)
    lst = np.full((n_pixels, T_MONTHS), np.nan, dtype=np.float32)

    # Query only the required columns; join to the temp pixel list.
    con.execute(
        f"""
        SELECT
            p.pixel_id,
            (p.year * 12 + p.month_of_year) - {START_TIME_IDX} AS t,
            p.ndvi,
            p.lst
        FROM read_parquet('{PANEL_FILE}') p
        JOIN ever_green_pixels eg USING(pixel_id)
        WHERE (p.ndvi IS NOT NULL) OR (p.lst IS NOT NULL)
          AND ((p.year * 12 + p.month_of_year) BETWEEN {START_TIME_IDX} AND {END_TIME_IDX})
        """
    )

    reader = con.fetch_record_batch(batch_size)
    total_rows = 0

    for batch in reader:
        total_rows += batch.num_rows
        b_pixel = batch.column(0).to_numpy(zero_copy_only=False)
        b_t = batch.column(1).to_numpy(zero_copy_only=False)

        # Map pixel_id -> row index via searchsorted (pixel_ids is sorted)
        row_idx = np.searchsorted(pixel_ids, b_pixel)

        b_ndvi = batch.column(2).to_numpy(zero_copy_only=False)
        b_lst = batch.column(3).to_numpy(zero_copy_only=False)

        # Assign (NaNs are fine for nulls)
        ndvi[row_idx, b_t] = b_ndvi.astype(np.float32, copy=False)
        lst[row_idx, b_t] = b_lst.astype(np.float32, copy=False)

    if total_rows == 0:
        raise RuntimeError("No rows returned when filling matrices. Check panel path and filters.")

    return ndvi, lst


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
    # Centered mean can be built from trailing mean by shifting.
    trail = trailing_mean(arr, window)
    out = np.full_like(arr, np.nan, dtype=np.float32)
    out[:, half : -half] = trail[:, window - 1 :][:, : arr.shape[1] - window + 1]
    return out


def first_sustained_run(above: np.ndarray, m: int, pre_window: int = 0, pre_max_above: int = 0) -> np.ndarray:
    """
    Return t0 index (0..T-1) for first run of length m where `above` is True.

    Optional "extensive transition" guard:
      - If pre_window > 0, also require that in the previous `pre_window` months
        (t0-pre_window .. t0-1), the count of `above` is <= pre_max_above.

    Returns -1 if no qualifying run exists.
    """
    if m < 1:
        raise ValueError("m must be >= 1")
    if pre_window < 0:
        raise ValueError("pre_window must be >= 0")
    if pre_window > 0 and (pre_max_above < 0 or pre_max_above > pre_window):
        raise ValueError("pre_max_above must be in [0, pre_window]")

    n, t = above.shape
    above_i = above.astype(np.int16, copy=False)
    cs = np.cumsum(above_i, axis=1, dtype=np.int32)
    cs = np.concatenate([np.zeros((n, 1), dtype=np.int32), cs], axis=1)  # (N, T+1)

    # Start positions for an m-length run are t0 in [0, T-m]
    window_sum = cs[:, m:] - cs[:, :-m]  # (N, T+1-m)
    eligible = window_sum == m

    if pre_window > 0:
        l = eligible.shape[1]  # T+1-m
        pre_ok = np.zeros_like(eligible, dtype=bool)
        if pre_window < l:
            # pre_sum at start t0: sum(above[t0-pre_window : t0]) = cs[t0] - cs[t0-pre_window]
            pre_sum = cs[:, pre_window:l] - cs[:, : l - pre_window]
            pre_ok[:, pre_window:] = pre_sum <= pre_max_above
        eligible = eligible & pre_ok

    has = eligible.any(axis=1)
    first = eligible.argmax(axis=1)
    return np.where(has, first, -1).astype(np.int32)


def plot_event_study(k_vals: np.ndarray, betas: np.ndarray, ses: np.ndarray, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.errorbar(
        k_vals,
        betas,
        yerr=1.96 * ses,
        fmt="o-",
        capsize=4,
        linewidth=2,
        color="#2E86AB",
        ecolor="#2E86AB",
    )
    ax.axhline(0, color="gray", linestyle="--", alpha=0.6)
    ax.axvline(0, color="black", linestyle=":", alpha=0.7)
    ax.set_xlabel("Event time k (months relative to first sustained greening)")
    ax.set_ylabel("Δ outcome (°C) relative to baseline")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def t_to_month_of_year() -> np.ndarray:
    """
    Month-of-year index for each panel column t in [0, T_MONTHS-1], encoded as 0..11.

    Panel uses time_idx = year*12 + month_of_year, where month_of_year is 1..12.
    """
    time_idx = START_TIME_IDX + np.arange(T_MONTHS, dtype=np.int32)
    return ((time_idx - 1) % 12).astype(np.int16, copy=False)


def pixel_month_of_year_means(mat: np.ndarray, t_moy: np.ndarray) -> np.ndarray:
    """
    Compute per-pixel month-of-year means: shape (N, 12).
    """
    n = mat.shape[0]
    out = np.full((n, 12), np.nan, dtype=np.float32)
    for m in range(12):
        cols = np.where(t_moy == m)[0]
        if cols.size == 0:
            continue
        out[:, m] = np.nanmean(mat[:, cols], axis=1).astype(np.float32, copy=False)
    return out


def window_outcome(
    lst: np.ndarray,
    idx: np.ndarray,
    window_start: int,
    window_end: int,
    outcome: str,
    t_moy: np.ndarray,
    lst_moy_mean: np.ndarray | None,
) -> np.ndarray:
    y0 = lst[idx, window_start : window_end + 1].astype(np.float32, copy=False)
    if outcome == "lst":
        return y0
    if outcome == "lst_anom_pixel_moy":
        if lst_moy_mean is None:
            raise ValueError("lst_moy_mean is required for outcome lst_anom_pixel_moy")
        moy = t_moy[window_start : window_end + 1]
        seasonal = lst_moy_mean[idx][:, moy]
        return y0 - seasonal
    if outcome == "lst_diff12":
        if window_start - 12 < 0:
            raise ValueError("window_start-12 must be >= 0 for outcome lst_diff12")
        y1 = lst[idx, window_start - 12 : window_end - 12 + 1].astype(np.float32, copy=False)
        return y0 - y1
    raise ValueError(f"Unknown outcome: {outcome}")


def baseline_vector(y: np.ndarray, baseline_pos: int, baseline_type: str) -> np.ndarray:
    if baseline_type == "k_-1":
        return y[:, baseline_pos].astype(np.float32, copy=False)
    if baseline_type == "mean_pre":
        return np.nanmean(y[:, : baseline_pos + 1], axis=1).astype(np.float32, copy=False)
    raise ValueError(f"Unknown baseline_type: {baseline_type}")


def pre_slope_mean_amp(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute (mean, slope, amplitude, n_obs) over columns of y (time dimension).

    Slope is the OLS slope of y on t with intercept, using available (non-NaN) points.
    """
    if y.ndim != 2:
        raise ValueError("y must be 2D")

    m = int(y.shape[1])
    t = np.arange(m, dtype=np.float64)
    t2 = t * t

    valid = ~np.isnan(y)
    n = valid.sum(axis=1).astype(np.float64)

    y_filled = np.where(valid, y, 0.0).astype(np.float64, copy=False)
    sum_y = y_filled.sum(axis=1, dtype=np.float64)

    v = valid.astype(np.float64, copy=False)
    sum_t = (v * t).sum(axis=1, dtype=np.float64)
    sum_t2 = (v * t2).sum(axis=1, dtype=np.float64)
    sum_ty = (y_filled * t).sum(axis=1, dtype=np.float64)

    mean_y = np.where(n > 0, sum_y / n, np.nan)
    mean_t = np.where(n > 0, sum_t / n, np.nan)

    cov_ty = sum_ty - (mean_t * sum_y)
    var_t = sum_t2 - (n * mean_t * mean_t)
    slope = np.where((n >= 2) & (var_t > 0), cov_ty / var_t, np.nan)

    amp = np.nanmax(y, axis=1) - np.nanmin(y, axis=1)
    amp = np.where(n > 0, amp.astype(np.float64, copy=False), np.nan)

    return mean_y, slope, amp, n


def compute_match_features(
    lst: np.ndarray,
    ndvi: np.ndarray,
    idx: np.ndarray,
    pre_start: int,
    pre_end: int,
) -> dict[str, np.ndarray]:
    """
    Compute pre-period features for matching/reweighting.
    """
    y_lst = lst[idx, pre_start : pre_end + 1].astype(np.float32, copy=False)
    y_ndvi = ndvi[idx, pre_start : pre_end + 1].astype(np.float32, copy=False)

    lst_mean, lst_slope, lst_amp, lst_n = pre_slope_mean_amp(y_lst)
    ndvi_mean, ndvi_slope, _ndvi_amp, ndvi_n = pre_slope_mean_amp(y_ndvi)

    return {
        "lst_mean": lst_mean,
        "lst_slope": lst_slope,
        "lst_amp": lst_amp,
        "lst_n": lst_n,
        "ndvi_mean": ndvi_mean,
        "ndvi_slope": ndvi_slope,
        "ndvi_n": ndvi_n,
    }


def cem_reweight_controls(
    treated_idx: np.ndarray,
    control_idx: np.ndarray,
    lst: np.ndarray,
    ndvi: np.ndarray,
    pre_start: int,
    pre_end: int,
    features: tuple[str, ...],
    bins: int,
    min_pre_obs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Coarsened exact matching (CEM) style reweighting of controls.

    - Bin pre-period features using treated quantiles.
    - Keep only strata with both treated and controls.
    - Weight controls within each stratum so that stratum counts match treated counts.
    """
    if treated_idx.size == 0 or control_idx.size == 0:
        return treated_idx[:0], control_idx[:0], np.empty((0,), dtype=np.float64), {
            "treated_raw": int(treated_idx.size),
            "treated_kept": 0,
            "controls_raw": int(control_idx.size),
            "controls_kept": 0,
            "strata_total": 0,
            "strata_kept": 0,
        }

    t_feat = compute_match_features(lst, ndvi, treated_idx, pre_start, pre_end)
    c_feat = compute_match_features(lst, ndvi, control_idx, pre_start, pre_end)

    # Validity mask: require enough pre observations for both LST + NDVI.
    valid_t = (t_feat["lst_n"] >= float(min_pre_obs)) & (t_feat["ndvi_n"] >= float(min_pre_obs))
    valid_c = (c_feat["lst_n"] >= float(min_pre_obs)) & (c_feat["ndvi_n"] >= float(min_pre_obs))

    bin_ids_t: list[np.ndarray] = []
    bin_ids_c: list[np.ndarray] = []
    n_bins: list[int] = []

    for f in features:
        xt = t_feat[f]
        xc = c_feat[f]

        ok_t = valid_t & np.isfinite(xt)
        ok_c = valid_c & np.isfinite(xc)

        if ok_t.sum() < 10:
            # Too few treated units to define bins robustly.
            valid_t &= False
            valid_c &= False
            break

        qs = np.quantile(xt[ok_t], np.linspace(0.0, 1.0, bins + 1))
        edges = np.unique(qs[1:-1])
        nb = int(edges.size + 1)

        bt = np.full(xt.shape, -1, dtype=np.int32)
        bc = np.full(xc.shape, -1, dtype=np.int32)
        bt[ok_t] = np.digitize(xt[ok_t], edges, right=False).astype(np.int32, copy=False)
        bc[ok_c] = np.digitize(xc[ok_c], edges, right=False).astype(np.int32, copy=False)

        bin_ids_t.append(bt)
        bin_ids_c.append(bc)
        n_bins.append(nb)

        valid_t &= bt >= 0
        valid_c &= bc >= 0

    if not features or (valid_t.sum() == 0) or (valid_c.sum() == 0):
        return treated_idx[:0], control_idx[:0], np.empty((0,), dtype=np.float64), {
            "treated_raw": int(treated_idx.size),
            "treated_kept": 0,
            "controls_raw": int(control_idx.size),
            "controls_kept": 0,
            "strata_total": 0,
            "strata_kept": 0,
        }

    # Mixed-radix stratum id.
    mult = 1
    stratum_t = np.zeros(treated_idx.shape, dtype=np.int32)
    stratum_c = np.zeros(control_idx.shape, dtype=np.int32)
    strata_total = 1
    for bt, bc, nb in zip(bin_ids_t, bin_ids_c, n_bins, strict=True):
        stratum_t = stratum_t + (mult * bt.astype(np.int32, copy=False))
        stratum_c = stratum_c + (mult * bc.astype(np.int32, copy=False))
        mult *= nb
        strata_total *= nb

    stratum_t[~valid_t] = -1
    stratum_c[~valid_c] = -1

    ct_t = np.bincount(stratum_t[valid_t], minlength=strata_total).astype(np.int32, copy=False)
    ct_c = np.bincount(stratum_c[valid_c], minlength=strata_total).astype(np.int32, copy=False)
    keep_strata = (ct_t > 0) & (ct_c > 0)

    keep_t = valid_t & keep_strata[stratum_t]
    keep_c = valid_c & keep_strata[stratum_c]

    if keep_t.sum() == 0 or keep_c.sum() == 0:
        return treated_idx[:0], control_idx[:0], np.empty((0,), dtype=np.float64), {
            "treated_raw": int(treated_idx.size),
            "treated_kept": 0,
            "controls_raw": int(control_idx.size),
            "controls_kept": 0,
            "strata_total": int(strata_total),
            "strata_kept": 0,
        }

    ct_tk = np.bincount(stratum_t[keep_t], minlength=strata_total).astype(np.int32, copy=False)
    ct_ck = np.bincount(stratum_c[keep_c], minlength=strata_total).astype(np.int32, copy=False)

    w_c = (ct_tk[stratum_c[keep_c]].astype(np.float64) / ct_ck[stratum_c[keep_c]].astype(np.float64)).astype(
        np.float64, copy=False
    )

    return (
        treated_idx[keep_t],
        control_idx[keep_c],
        w_c,
        {
            "treated_raw": int(treated_idx.size),
            "treated_kept": int(keep_t.sum()),
            "controls_raw": int(control_idx.size),
            "controls_kept": int(keep_c.sum()),
            "strata_total": int(strata_total),
            "strata_kept": int((ct_tk > 0).sum()),
        },
    )


def weighted_mean_and_varmean(x: np.ndarray, valid: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Weighted mean per column and an approximate variance of the weighted mean.

    var(mean)_k ≈ sum_i w_i^2 (x_ik - μ_k)^2 / (sum_i w_i)^2, using available (valid) entries.
    """
    w = weights.astype(np.float64, copy=False)
    w2 = (w * w).astype(np.float64, copy=False)

    x0 = np.where(valid, x, 0.0).astype(np.float64, copy=False)
    v0 = valid.astype(np.float64, copy=False)

    W = np.sum(v0 * w[:, None], axis=0, dtype=np.float64)
    A = np.sum(v0 * w2[:, None], axis=0, dtype=np.float64)

    B = np.sum(x0 * w[:, None], axis=0, dtype=np.float64)
    D = np.sum(x0 * w2[:, None], axis=0, dtype=np.float64)
    E = np.sum((x0 * x0) * w2[:, None], axis=0, dtype=np.float64)

    mu = np.where(W > 0, B / W, np.nan)
    var_mean = np.where(
        W > 0,
        (E - 2.0 * mu * D + (mu * mu) * A) / (W * W),
        np.nan,
    )
    var_mean = np.where(var_mean >= 0, var_mean, 0.0)
    return mu, var_mean


def main() -> int:
    params = parse_args()

    if not PANEL_FILE.exists():
        raise SystemExit(f"Panel file not found: {PANEL_FILE}")

    t_start = time.time()
    print("[Phase 5e] Extensive greening event study")
    print("=" * 70)
    print("Parameters:")
    for k, v in asdict(params).items():
        print(f"  - {k}: {v}")
    print(f"Panel months: {T_MONTHS} (t=0 is {START_YEAR}-{START_MONTH:02d})")

    # Step 1/5: Risk set + matrices (cacheable)
    cached = try_load_cached_matrices(params)
    if cached is not None:
        pixel_ids, ndvi, lst = cached
        paths = _cache_paths(params)
        print("\nStep 1/5: Loading cached ever-green risk set + matrices...")
        print(f"  Cache key: {paths['key']}")
        print(f"  Ever-green pixels: {len(pixel_ids):,}")
        print(f"  Matrices: ndvi {ndvi.shape}, lst {lst.shape}")
    else:
        con = duckdb.connect()
        con.execute(f"PRAGMA threads={int(params.threads)}")

        print("\nStep 1/5: Building ever-green risk set...")
        t0 = time.time()
        pixel_ids = make_ever_green_pixels(con, params)
        print(f"  Ever-green pixels: {len(pixel_ids):,} ({time.time() - t0:.1f}s)")

        print("\nStep 2/5: Loading NDVI/LST matrices for risk set (streaming)...")
        t0 = time.time()
        ndvi, lst = stream_fill_matrices(con, pixel_ids, batch_size=1_000_000)
        print(f"  Loaded matrices: ndvi {ndvi.shape}, lst {lst.shape} ({time.time() - t0:.1f}s)")

        print("\n  Writing cache...")
        t1 = time.time()
        write_cache(params, pixel_ids, ndvi, lst)
        print(f"  Cache write done ({time.time() - t1:.1f}s)")
        con.close()

    # Step 3/5: Define treatment timing t0 (first sustained greening)
    print("\nStep 3/5: Computing treatment timing (t0) from NDVI...")
    t0 = time.time()
    if params.smooth_type == "none":
        ndvi_s = ndvi
    elif params.smooth_type == "trailing_mean":
        ndvi_s = trailing_mean(ndvi, params.smooth_window)
    else:
        ndvi_s = centered_mean(ndvi, params.smooth_window)

    above = (ndvi_s > params.ndvi_threshold) & (~np.isnan(ndvi_s))
    threshold_crossers = int(above.any(axis=1).sum())
    if params.pre_window > 0:
        extensive_entry_idx = first_sustained_run(
            above,
            1,
            pre_window=params.pre_window,
            pre_max_above=params.pre_max_above,
        )
        extensive_entry_crossers = int((extensive_entry_idx >= 0).sum())
        del extensive_entry_idx
    else:
        extensive_entry_crossers = threshold_crossers

    if params.persistence_m > 1:
        persistent_without_preguard_idx = first_sustained_run(above, params.persistence_m)
        persistent_without_preguard = int((persistent_without_preguard_idx >= 0).sum())
        del persistent_without_preguard_idx
    else:
        persistent_without_preguard = threshold_crossers

    t0_idx = first_sustained_run(
        above,
        params.persistence_m,
        pre_window=params.pre_window,
        pre_max_above=params.pre_max_above,
    )  # -1 for never

    treated_any = int(np.sum(t0_idx >= 0))
    print(f"  Treated (ever crosses with persistence M): {treated_any:,} / {len(pixel_ids):,}")

    # Support constraints for baseline window
    min_g = params.k_pre  # g-K_PRE >= 0
    if params.outcome == "lst_diff12":
        # Need (g-K_PRE)-12 >= 0 to compute 12-month differenced outcomes for the full window.
        min_g = params.k_pre + 12
    max_g = (T_MONTHS - 1) - params.k_post  # g+K_POST <= T-1
    supported = (t0_idx >= 0) & (t0_idx >= min_g) & (t0_idx <= max_g)
    treated_supported = int(np.sum(supported))
    print(f"  Treated with event-window support (k=-{params.k_pre}..+{params.k_post}): {treated_supported:,}")
    print(f"  ({time.time() - t0:.1f}s)")

    # Save treatment timing table
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tag_suffix = f"_{params.tag}" if params.tag else ""
    t0_time_idx = np.where(t0_idx >= 0, START_TIME_IDX + t0_idx, -1).astype(np.int64)
    t0_tbl = pa.table({"pixel_id": pa.array(pixel_ids), "t0_time_idx": pa.array(t0_time_idx)})
    t0_path = REPORT_DIR / f"phase5e_treatment_times_extensive{tag_suffix}.parquet"
    pq.write_table(t0_tbl, t0_path)
    print(f"  Saved treatment times: {t0_path}")

    # Step 4: Event-study estimation
    print(f"\nStep 4/5: Estimating event-study effects (controls: {params.control_type})...")
    t0 = time.time()

    t_moy = t_to_month_of_year()
    lst_moy_mean = None
    if params.outcome == "lst_anom_pixel_moy":
        print("  Computing per-pixel month-of-year LST means for anomaly outcome...")
        t_anom = time.time()
        lst_moy_mean = pixel_month_of_year_means(lst, t_moy)
        print(f"  Done ({time.time() - t_anom:.1f}s)")

    k_vals_full = np.arange(-params.k_pre, params.k_post + 1, dtype=int)
    l = len(k_vals_full)

    # Accumulators over cohorts
    num = np.zeros(l, dtype=np.float64)
    den = np.zeros(l, dtype=np.float64)
    var_acc = np.zeros(l, dtype=np.float64)

    cohorts = np.unique(t0_idx[supported])
    cohorts = cohorts[cohorts >= 0]
    print(f"  Cohorts with support: {len(cohorts)}")

    rng = np.random.default_rng(params.seed)

    used_cohorts = 0
    treated_units_used_total = 0
    treated_units_used_by_cohort: list[dict] = []
    reversal_stats_by_cohort: list[dict] = []
    cohort_match_stats: list[dict] = []
    control_stats_by_cohort: list[dict] = []
    controls_used_any = np.zeros(pixel_ids.size, dtype=bool)
    for g in cohorts:
        treated_idx = np.where(supported & (t0_idx == g))[0]

        window_start = int(g - params.k_pre)
        window_end = int(g + params.k_post)
        baseline_idx = int(g - 1)
        baseline_pos = baseline_idx - window_start

        treated_raw = int(treated_idx.size)
        if treated_raw < params.min_treated_per_cohort:
            continue

        # (Step 2) Handle post-adoption reversals for treated units.
        if params.treated_reversal == "stable_post":
            # Keep treated pixels that remain above threshold for every post month in [g..g+K_POST].
            if treated_idx.size > 0:
                stable = above[treated_idx, int(g) : window_end + 1].all(axis=1)
                treated_idx = treated_idx[stable]
        elif params.treated_reversal == "censor_after_drop":
            # Implemented later by censoring treated outcomes; no unit drop here.
            pass
        elif params.treated_reversal != "none":
            raise RuntimeError(f"Unknown treated_reversal: {params.treated_reversal}")

        treated_kept = int(treated_idx.size)
        if treated_kept == 0:
            continue

        control_diag = {
            "cohort_t0": int(g),
            "treated_raw": treated_raw,
            "treated_after_reversal_filter": treated_kept,
        }

        if params.control_type == "cohort_stable":
            # Controls must be untreated through the post window
            cutoff = int(g + params.k_post)
            if params.controls_future_treated_only:
                control_mask = (t0_idx > cutoff) & (t0_idx != g)
            else:
                control_mask = ((t0_idx < 0) | (t0_idx > cutoff)) & (t0_idx != g)
            control_idx = np.where(control_mask)[0]
            control_diag["controls_initial"] = int(control_idx.size)

            if params.control_match_pre and params.pre_window > 0:
                pre_start = int(g - params.pre_window)
                if pre_start >= 0:
                    pre_cnt = above[control_idx, pre_start:g].sum(axis=1)
                    control_idx = control_idx[pre_cnt <= params.pre_max_above]
                else:
                    control_idx = control_idx[:0]
            control_diag["controls_after_preperiod_match"] = int(control_idx.size)

            if params.control_below == "baseline":
                control_idx = control_idx[~above[control_idx, baseline_idx]]
            elif params.control_below == "baseline_event":
                control_idx = control_idx[(~above[control_idx, baseline_idx]) & (~above[control_idx, g])]
            elif params.control_below == "full_window":
                control_idx = control_idx[~above[control_idx, window_start : window_end + 1].any(axis=1)]
            control_diag["controls_after_below_threshold_filter"] = int(control_idx.size)

            if params.max_controls_per_cohort and control_idx.size > params.max_controls_per_cohort:
                control_idx = rng.choice(control_idx, size=params.max_controls_per_cohort, replace=False)
            control_diag["controls_after_sampling"] = int(control_idx.size)

            control_weights = None
            if params.control_weighting == "cem":
                treated_idx, control_idx, control_weights, mi = cem_reweight_controls(
                    treated_idx=treated_idx,
                    control_idx=control_idx,
                    lst=lst,
                    ndvi=ndvi,
                    pre_start=window_start,
                    pre_end=baseline_idx,
                    features=params.cem_features,
                    bins=params.cem_bins,
                    min_pre_obs=params.match_min_pre_obs,
                )
                mi["cohort_t0"] = int(g)
                cohort_match_stats.append(mi)
                if treated_idx.size < params.min_treated_per_cohort:
                    continue
                treated_kept = int(treated_idx.size)
            control_diag["treated_after_matching"] = int(treated_idx.size)
            control_diag["controls_after_matching"] = int(control_idx.size)

            # Treated deltas (relative to baseline)
            y_t32 = window_outcome(lst, treated_idx, window_start, window_end, params.outcome, t_moy, lst_moy_mean)
            b_t32 = baseline_vector(y_t32, baseline_pos, params.baseline_type)
            d_t = y_t32.astype(np.float64, copy=False) - b_t32.astype(np.float64, copy=False)[:, None]

            # If requested, censor treated outcomes after the first month below threshold post adoption.
            if params.treated_reversal == "censor_after_drop":
                post = above[treated_idx, int(g) : window_end + 1]
                any_drop = (~post).any(axis=1)
                first_drop_rel = np.where(any_drop, (~post).argmax(axis=1), post.shape[1]).astype(np.int32, copy=False)
                drop_pos = (int(g) - window_start) + first_drop_rel  # position in [0..L]
                tcols = np.arange(d_t.shape[1], dtype=np.int32)[None, :]
                censor = tcols >= drop_pos[:, None]
                d_t[censor] = np.nan
                reversal_stats_by_cohort.append(
                    {
                        "cohort_t0": int(g),
                        "treated_raw": treated_raw,
                        "treated_kept": treated_kept,
                        "treated_any_drop_post": int(any_drop.sum()),
                        "treated_drop_share_post": float(any_drop.mean()) if treated_kept else None,
                    }
                )

            m_t = np.nanmean(d_t, axis=0)
            v_t = np.nanvar(d_t, axis=0, ddof=1)
            n_t = np.sum(~np.isnan(d_t), axis=0).astype(np.float64)
            var_mean_t = np.where(n_t > 1, v_t / n_t, np.nan)

            yc32 = window_outcome(lst, control_idx, window_start, window_end, params.outcome, t_moy, lst_moy_mean)
            bc32 = baseline_vector(yc32, baseline_pos, params.baseline_type)
            d_c = yc32 - bc32[:, None]

            if control_weights is None:
                d_c64 = d_c.astype(np.float64, copy=False)
                m_c = np.nanmean(d_c64, axis=0)
                v_c = np.nanvar(d_c64, axis=0, ddof=1)
                n_c = np.sum(~np.isnan(d_c64), axis=0).astype(np.float64)
                var_mean_c = np.where(n_c > 1, v_c / n_c, np.nan)
            else:
                valid_w = ~np.isnan(d_c)
                m_c, var_mean_c = weighted_mean_and_varmean(d_c, valid_w, control_weights)
            control_units_for_union = control_idx
            eligible_controls_by_k = np.full(l, int(control_idx.size), dtype=np.int64)
            valid_controls_by_k = np.sum(~np.isnan(d_c), axis=0).astype(np.int64)
        else:
            # Not-yet-treated controls (risk set varies with event time):
            # Controls must be untreated at baseline (g-1), and at calendar time (g+k).
            if params.controls_future_treated_only:
                control_pool_mask = (t0_idx > baseline_idx) & (t0_idx != g)
            else:
                control_pool_mask = ((t0_idx < 0) | (t0_idx > baseline_idx)) & (t0_idx != g)
            control_pool = np.where(control_pool_mask)[0]
            control_diag["controls_initial"] = int(control_pool.size)

            if params.control_match_pre and params.pre_window > 0:
                pre_start = int(g - params.pre_window)
                if pre_start >= 0:
                    pre_cnt = above[control_pool, pre_start:g].sum(axis=1)
                    control_pool = control_pool[pre_cnt <= params.pre_max_above]
                else:
                    control_pool = control_pool[:0]
            control_diag["controls_after_preperiod_match"] = int(control_pool.size)

            if params.control_below == "baseline":
                control_pool = control_pool[~above[control_pool, baseline_idx]]
            elif params.control_below == "baseline_event":
                control_pool = control_pool[(~above[control_pool, baseline_idx]) & (~above[control_pool, g])]
            elif params.control_below == "full_window":
                control_pool = control_pool[~above[control_pool, window_start : window_end + 1].any(axis=1)]
            control_diag["controls_after_below_threshold_filter"] = int(control_pool.size)

            if params.max_controls_per_cohort and control_pool.size > params.max_controls_per_cohort:
                control_pool = rng.choice(control_pool, size=params.max_controls_per_cohort, replace=False)
            control_diag["controls_after_sampling"] = int(control_pool.size)

            control_weights = None
            if params.control_weighting == "cem":
                treated_idx, control_pool, control_weights, mi = cem_reweight_controls(
                    treated_idx=treated_idx,
                    control_idx=control_pool,
                    lst=lst,
                    ndvi=ndvi,
                    pre_start=window_start,
                    pre_end=baseline_idx,
                    features=params.cem_features,
                    bins=params.cem_bins,
                    min_pre_obs=params.match_min_pre_obs,
                )
                mi["cohort_t0"] = int(g)
                cohort_match_stats.append(mi)
                if treated_idx.size < params.min_treated_per_cohort:
                    continue
                treated_kept = int(treated_idx.size)
            control_diag["treated_after_matching"] = int(treated_idx.size)
            control_diag["controls_after_matching"] = int(control_pool.size)

            # Treated deltas (relative to baseline)
            y_t32 = window_outcome(lst, treated_idx, window_start, window_end, params.outcome, t_moy, lst_moy_mean)
            b_t32 = baseline_vector(y_t32, baseline_pos, params.baseline_type)
            d_t = y_t32.astype(np.float64, copy=False) - b_t32.astype(np.float64, copy=False)[:, None]

            # If requested, censor treated outcomes after the first month below threshold post adoption.
            if params.treated_reversal == "censor_after_drop":
                post = above[treated_idx, int(g) : window_end + 1]
                any_drop = (~post).any(axis=1)
                first_drop_rel = np.where(any_drop, (~post).argmax(axis=1), post.shape[1]).astype(np.int32, copy=False)
                drop_pos = (int(g) - window_start) + first_drop_rel  # position in [0..L]
                tcols = np.arange(d_t.shape[1], dtype=np.int32)[None, :]
                censor = tcols >= drop_pos[:, None]
                d_t[censor] = np.nan
                reversal_stats_by_cohort.append(
                    {
                        "cohort_t0": int(g),
                        "treated_raw": treated_raw,
                        "treated_kept": treated_kept,
                        "treated_any_drop_post": int(any_drop.sum()),
                        "treated_drop_share_post": float(any_drop.mean()) if treated_kept else None,
                    }
                )
            elif params.treated_reversal == "stable_post":
                reversal_stats_by_cohort.append(
                    {
                        "cohort_t0": int(g),
                        "treated_raw": treated_raw,
                        "treated_kept": treated_kept,
                        "treated_any_drop_post": None,
                        "treated_drop_share_post": None,
                    }
                )
            elif params.treated_reversal == "none":
                reversal_stats_by_cohort.append(
                    {
                        "cohort_t0": int(g),
                        "treated_raw": treated_raw,
                        "treated_kept": treated_kept,
                        "treated_any_drop_post": None,
                        "treated_drop_share_post": None,
                    }
                )

            m_t = np.nanmean(d_t, axis=0)
            v_t = np.nanvar(d_t, axis=0, ddof=1)
            n_t = np.sum(~np.isnan(d_t), axis=0).astype(np.float64)
            var_mean_t = np.where(n_t > 1, v_t / n_t, np.nan)

            t0_pool = t0_idx[control_pool].astype(np.int32, copy=False)
            cutoffs = (g + k_vals_full).astype(np.int32, copy=False)  # calendar time for each k

            yc32 = window_outcome(lst, control_pool, window_start, window_end, params.outcome, t_moy, lst_moy_mean)
            bc32 = baseline_vector(yc32, baseline_pos, params.baseline_type)
            d_c_pool = yc32 - bc32[:, None]

            eligible = (t0_pool[:, None] < 0) | (t0_pool[:, None] > cutoffs[None, :])
            valid_c = eligible & (~np.isnan(d_c_pool))

            if control_weights is None:
                n_c = valid_c.sum(axis=0).astype(np.float64)
                x = np.where(valid_c, d_c_pool, 0.0)
                s = x.sum(axis=0, dtype=np.float64)
                ss = np.sum(x * x, axis=0, dtype=np.float64)

                m_c = np.where(n_c > 0, s / n_c, np.nan)
                v_c = np.where(n_c > 1, (ss - (s * s) / n_c) / (n_c - 1.0), np.nan)
                var_mean_c = np.where(n_c > 1, v_c / n_c, np.nan)
            else:
                m_c, var_mean_c = weighted_mean_and_varmean(d_c_pool, valid_c, control_weights)
            control_units_for_union = control_pool
            eligible_controls_by_k = eligible.sum(axis=0).astype(np.int64)
            valid_controls_by_k = valid_c.sum(axis=0).astype(np.int64)

        controls_used_any[control_units_for_union] = True
        control_diag["eligible_controls_by_event_time"] = {
            str(int(k)): int(n) for k, n in zip(k_vals_full, eligible_controls_by_k)
        }
        control_diag["valid_outcome_controls_by_event_time"] = {
            str(int(k)): int(n) for k, n in zip(k_vals_full, valid_controls_by_k)
        }
        for k_target in (-12, -2, 0, 12, 24):
            if k_target in k_vals_full:
                pos = int(np.where(k_vals_full == k_target)[0][0])
                control_diag[f"eligible_controls_k{k_target:+d}"] = int(eligible_controls_by_k[pos])
                control_diag[f"valid_outcome_controls_k{k_target:+d}"] = int(valid_controls_by_k[pos])
        control_stats_by_cohort.append(control_diag)

        att = m_t - m_c

        # Cohort-level SE (difference in means), then combine with treated-count weights
        se2 = var_mean_t + var_mean_c

        w = n_t  # treated-count weights (per k)
        valid = np.isfinite(att) & np.isfinite(se2) & (w > 0)

        num[valid] += w[valid] * att[valid]
        den[valid] += w[valid]
        var_acc[valid] += (w[valid] ** 2) * se2[valid]

        used_cohorts += 1
        treated_units_used_total += treated_kept
        treated_units_used_by_cohort.append(
            {
                "cohort_t0": int(g),
                "treated_raw": treated_raw,
                "treated_kept": treated_kept,
            }
        )

    if used_cohorts == 0:
        raise RuntimeError(
            "No cohorts met min-treated-per-cohort after support filters. "
            "Try lowering --min-treated-per-cohort or using --test-pixels."
        )

    beta = np.where(den > 0, num / den, np.nan)
    se = np.where(den > 0, np.sqrt(var_acc) / den, np.nan)

    # If baseline is k=-1, the k=-1 coefficient is 0 by construction.
    if params.baseline_type == "k_-1":
        idx_ref = int(np.where(k_vals_full == -1)[0][0])
        beta[idx_ref] = 0.0
        se[idx_ref] = 0.0

    print(f"  Used cohorts: {used_cohorts}")
    print(f"  ({time.time() - t0:.1f}s)")

    # Step 5: Save outputs
    print("\nStep 5/5: Saving report + figure...")
    t0 = time.time()

    # Plot excludes k=-1 only when it is the reference/baseline.
    mask_plot = (k_vals_full != -1) if params.baseline_type == "k_-1" else np.ones_like(k_vals_full, dtype=bool)
    k_plot = k_vals_full[mask_plot]
    b_plot = beta[mask_plot]
    se_plot = se[mask_plot]

    fig_path = FIGS_DIR / f"phase5e_event_study_extensive{tag_suffix}.png"
    controls_label = (
        f"controls not-yet-treated (t0 > g+k)" if params.control_type == "not_yet_treated" else f"controls stable through k=+{params.k_post}"
    )
    pre_label = (
        f", pre={params.pre_window}m(max_above={params.pre_max_above})" if params.pre_window > 0 else ""
    )
    outcome_label = {
        "lst": "LST levels",
        "lst_anom_pixel_moy": "LST anomaly (pixel month-of-year)",
        "lst_diff12": "Δ12 LST (12-month difference)",
    }[params.outcome]
    baseline_label = (
        "k=-1" if params.baseline_type == "k_-1" else f"mean pre (k=-{params.k_pre}..-1)"
    )
    weight_label = ""
    if params.control_weighting == "cem":
        feats = "+".join(params.cem_features)
        weight_label = f"; controls reweighted (CEM bins={params.cem_bins}, feats={feats})"
    title = (
        f"Phase 5e Event Study (Extensive Greening): {outcome_label}, baseline={baseline_label}{weight_label}\n"
        f"NDVI>{params.ndvi_threshold}, smooth={params.smooth_type}({params.smooth_window}), M={params.persistence_m}{pre_label}\n"
        f"Risk set: ever-green (>= {params.min_green_months} months > {params.ndvi_threshold}); "
        f"{controls_label}"
    )
    plot_event_study(k_plot, b_plot, se_plot, fig_path, title)

    controls_design = (
        {
            "type": "not_yet_treated",
            "definition": "t0 is NULL OR t0 > g + k (and t0 > g-1)",
            "max_controls_per_cohort": params.max_controls_per_cohort,
            "control_below": params.control_below,
            "control_match_pre": params.control_match_pre,
            "controls_future_treated_only": params.controls_future_treated_only,
            "weighting": {
                "type": params.control_weighting,
                "cem_bins": params.cem_bins,
                "cem_features": list(params.cem_features),
                "match_min_pre_obs": params.match_min_pre_obs,
            },
        }
        if params.control_type == "not_yet_treated"
        else {
            "type": "cohort_stable",
            "definition": "t0 is NULL OR t0 > g + k_post",
            "max_controls_per_cohort": params.max_controls_per_cohort,
            "control_below": params.control_below,
            "control_match_pre": params.control_match_pre,
            "controls_future_treated_only": params.controls_future_treated_only,
            "weighting": {
                "type": params.control_weighting,
                "cem_bins": params.cem_bins,
                "cem_features": list(params.cem_features),
                "match_min_pre_obs": params.match_min_pre_obs,
            },
        }
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": "5e",
        "design": {
            "outcome": {
                "type": params.outcome,
                "baseline_type": params.baseline_type,
            },
            "treatment_type": "extensive",
            "risk_set": {
                "type": "ever_green",
                "ndvi_threshold": params.ndvi_threshold,
                "min_green_months": params.min_green_months,
            },
            "treatment_timing": {
                "definition": "first_sustained_crossing",
                "ndvi_threshold": params.ndvi_threshold,
                "smooth_type": params.smooth_type,
                "smooth_window": params.smooth_window,
                "persistence_m": params.persistence_m,
                "pre_window": params.pre_window,
                "pre_max_above": params.pre_max_above,
                "treated_reversal": params.treated_reversal,
                "uses_future_information_in_smoothing": bool(
                    params.smooth_type == "centered_mean" and params.smooth_window > 1
                ),
                "uses_post_entry_information_for_persistence": bool(params.persistence_m > 1),
                "estimand_conditioning": (
                    "onset of a retrospectively confirmed sustained run"
                    if params.persistence_m > 1
                    else "first qualifying threshold entry"
                ),
            },
            "event_window": {
                "k_pre": params.k_pre,
                "k_post": params.k_post,
                "baseline": ("k=-1" if params.baseline_type == "k_-1" else f"mean_pre(k=-{params.k_pre}..-1)"),
            },
            "controls": controls_design,
        },
        "data": {
            "panel_file": str(PANEL_FILE),
            "start_time_idx": START_TIME_IDX,
            "end_time_idx": END_TIME_IDX,
            "t_months": T_MONTHS,
            "ever_green_pixels": int(pixel_ids.size),
            "treated_any": treated_any,
            "treated_supported": treated_supported,
            "cohorts_supported": int(len(cohorts)),
            "cohorts_used": int(used_cohorts),
            "treated_units_used_total": int(treated_units_used_total),
            "treatment_sample_attrition": {
                "risk_set": int(pixel_ids.size),
                "ever_smoothed_threshold_crossing": threshold_crossers,
                "crossing_after_preperiod_guard": extensive_entry_crossers,
                "persistent_run_without_preperiod_guard": persistent_without_preguard,
                "persistent_run_after_preperiod_guard": treated_any,
                "full_event_window_support": treated_supported,
                "minimum_cohort_size_and_estimator_filters": int(treated_units_used_total),
            },
            "treated_units_used_by_cohort": treated_units_used_by_cohort,
            "unique_control_units_used": int(controls_used_any.sum()),
            "control_stats_by_cohort": control_stats_by_cohort,
            "reversal_stats_by_cohort": reversal_stats_by_cohort,
            "match_stats_by_cohort": cohort_match_stats,
        },
        "results": {
            "k": k_vals_full.tolist(),
            "beta": [float(x) if np.isfinite(x) else None for x in beta],
            "se": [float(x) if np.isfinite(x) else None for x in se],
            "ci95_lower": [float(x - 1.96 * s) if np.isfinite(x) else None for x, s in zip(beta, se)],
            "ci95_upper": [float(x + 1.96 * s) if np.isfinite(x) else None for x, s in zip(beta, se)],
        },
        "artifacts": {
            "figure_path": str(fig_path),
            "treatment_times_path": str(t0_path),
        },
        "execution_time_seconds": float(round(time.time() - t_start, 1)),
    }

    report_path = REPORT_DIR / f"phase5e_event_study_extensive_report{tag_suffix}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"  Figure: {fig_path}")
    print(f"  Report: {report_path}")
    print(f"  ({time.time() - t0:.1f}s)")
    print(f"\nDone in {time.time() - t_start:.1f}s")

    return 0


if __name__ == "__main__":
    sys.exit(main())
