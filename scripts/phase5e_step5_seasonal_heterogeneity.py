#!/usr/bin/env python3
"""
Phase 5e - Step 5: seasonal heterogeneity (Summer vs Winter).

Default season definition:
  - Summer = May–Sep
  - Winter = Dec–Feb

Estimator:
  Stacked cohort regression on the Phase 5e stacked dataset (unit FE + year-month FE),
  but with a *post* indicator interacted with season rather than a full event-time curve.

Regression (on Summer/Winter months only):
  Y_{i,g,t} = alpha_{i,g} + gamma_t
              + b_post * (Treated_{i,g} * Post_{g,t})
              + b_post_summer * (Treated_{i,g} * Post_{g,t} * Summer_t)
              + b_treated_summer * (Treated_{i,g} * Summer_t)
              + eps

Interpretation:
  - Winter post effect: b_post
  - Summer post effect: b_post + b_post_summer
  - Summer minus Winter: b_post_summer

Notes:
  - Post_{g,t} is 1 for k=t-g >= 0 (months after adoption in cohort g), else 0.
  - Controls are not-yet-treated (future-treated by default) and included only while untreated at time t.
  - Standard errors are clustered by the original pixel_id (implemented by clustering on risk-set row index).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).parent.parent / "reports" / "cache" / "matplotlib"),
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_DIR = Path(__file__).parent.parent
DATA_DIR = REPO_DIR / "data" / "analysis"
PANEL_FILE = DATA_DIR / "panel_enriched.parquet"

REPORT_DIR = REPO_DIR / "reports"
FIGS_DIR = REPORT_DIR / "Figs"
CACHE_DIR_DEFAULT = REPORT_DIR / "cache" / "phase5e"

# Panel start/end (Apr 2013 .. Dec 2024)
START_YEAR = 2013
START_MONTH = 4
END_YEAR = 2024
END_MONTH = 12

START_TIME_IDX = START_YEAR * 12 + START_MONTH
END_TIME_IDX = END_YEAR * 12 + END_MONTH
T_MONTHS = END_TIME_IDX - START_TIME_IDX + 1  # 141


@dataclass(frozen=True)
class Params:
    ndvi_threshold: float
    min_green_months: int
    smooth_type: str
    smooth_window: int
    k_pre: int
    k_post: int
    pre_window: int
    pre_max_above: int
    control_below: str
    control_match_pre: bool
    controls_future_treated_only: bool
    min_treated_per_cohort: int
    max_controls_per_cohort: int
    seed: int
    tag: str
    cache_dir: str
    treatment_times_tag: str
    max_iter_demean: int
    summer_months: tuple[int, ...]
    winter_months: tuple[int, ...]


def parse_args() -> Params:
    p = argparse.ArgumentParser(description="Phase 5e Step 5: seasonal heterogeneity (stacked cohort regression)")
    p.add_argument("--ndvi-threshold", type=float, default=0.2)
    p.add_argument("--min-green-months", type=int, default=3)
    p.add_argument(
        "--smooth-type",
        type=str,
        default="centered_mean",
        choices=["none", "trailing_mean", "centered_mean"],
    )
    p.add_argument("--smooth-window", type=int, default=3)
    p.add_argument("--k-pre", type=int, default=12)
    p.add_argument("--k-post", type=int, default=24)
    p.add_argument("--pre-window", type=int, default=12)
    p.add_argument("--pre-max-above", type=int, default=0)
    p.add_argument(
        "--control-below",
        type=str,
        default="baseline_event",
        choices=["none", "baseline", "baseline_event", "full_window"],
    )
    p.add_argument("--no-control-match-pre", action="store_true")
    p.add_argument("--controls-include-never-treated", action="store_true")
    p.add_argument("--min-treated-per-cohort", type=int, default=200)
    p.add_argument(
        "--max-controls-per-cohort",
        type=int,
        default=5000,
        help="Downsample controls per cohort for tractability (default: 5,000).",
    )
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--tag", type=str, default="step5_seasonal")
    p.add_argument("--cache-dir", type=str, default=str(CACHE_DIR_DEFAULT))
    p.add_argument(
        "--treatment-times-tag",
        type=str,
        default="final",
        help="Tag used to load `reports/phase5e_treatment_times_extensive_<tag>.parquet`.",
    )
    p.add_argument("--max-iter-demean", type=int, default=15)
    p.add_argument(
        "--summer-months",
        type=str,
        default="5,6,7,8,9",
        help="Comma-separated month numbers for the hot/summer season (1=Jan, ..., 12=Dec).",
    )
    p.add_argument(
        "--winter-months",
        type=str,
        default="12,1,2",
        help="Comma-separated month numbers for the cool/winter season (1=Jan, ..., 12=Dec).",
    )
    a = p.parse_args()

    if a.smooth_type == "centered_mean" and (int(a.smooth_window) % 2 == 0):
        raise SystemExit("--smooth-window must be odd for --smooth-type centered_mean")
    if int(a.k_pre) < 1 or int(a.k_post) < 1:
        raise SystemExit("--k-pre and --k-post must be >= 1")
    if int(a.max_controls_per_cohort) < 100:
        raise SystemExit("--max-controls-per-cohort should be >= 100")

    summer_months = parse_month_list(a.summer_months)
    winter_months = parse_month_list(a.winter_months)
    if set(summer_months) & set(winter_months):
        raise SystemExit("--summer-months and --winter-months must be disjoint")

    return Params(
        ndvi_threshold=float(a.ndvi_threshold),
        min_green_months=int(a.min_green_months),
        smooth_type=str(a.smooth_type),
        smooth_window=int(a.smooth_window),
        k_pre=int(a.k_pre),
        k_post=int(a.k_post),
        pre_window=int(a.pre_window),
        pre_max_above=int(a.pre_max_above),
        control_below=str(a.control_below),
        control_match_pre=not bool(a.no_control_match_pre),
        controls_future_treated_only=not bool(a.controls_include_never_treated),
        min_treated_per_cohort=int(a.min_treated_per_cohort),
        max_controls_per_cohort=int(a.max_controls_per_cohort),
        seed=int(a.seed),
        tag=str(a.tag).strip(),
        cache_dir=str(a.cache_dir),
        treatment_times_tag=str(a.treatment_times_tag).strip(),
        max_iter_demean=int(a.max_iter_demean),
        summer_months=summer_months,
        winter_months=winter_months,
    )


MONTH_NAMES = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dec",
}


def parse_month_list(value: str) -> tuple[int, ...]:
    try:
        months = tuple(int(x.strip()) for x in value.split(",") if x.strip())
    except ValueError as exc:
        raise SystemExit(f"Invalid month list: {value}") from exc
    if not months:
        raise SystemExit("Season month lists cannot be empty")
    if any(m < 1 or m > 12 for m in months):
        raise SystemExit("Season months must be in 1..12")
    if len(set(months)) != len(months):
        raise SystemExit("Season month lists cannot contain duplicates")
    return months


def month_label(months: Sequence[int]) -> str:
    return ", ".join(MONTH_NAMES[m] for m in months)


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


def t_to_month_of_year() -> np.ndarray:
    """
    Month-of-year index for each panel column t in [0, T_MONTHS-1], encoded as 0..11 (Jan..Dec).
    """
    time_idx = START_TIME_IDX + np.arange(T_MONTHS, dtype=np.int32)
    return ((time_idx - 1) % 12).astype(np.int16, copy=False)


def load_treatment_times(tag: str) -> pd.DataFrame:
    p = REPORT_DIR / f"phase5e_treatment_times_extensive_{tag}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"Treatment times parquet not found: {p}")
    return pd.read_parquet(p)[["pixel_id", "t0_time_idx"]]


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
        f"No matching Phase 5e risk-set cache found in {cache_dir} for ndvi_threshold={ndvi_threshold}, min_green_months={min_green_months}."
    )


def load_riskset_matrices(meta: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pixel_ids = np.load(meta["artifacts"]["pixel_ids_path"], mmap_mode="r").astype(np.int64, copy=False)
    ndvi = np.load(meta["artifacts"]["ndvi_path"], mmap_mode="r")
    lst = np.load(meta["artifacts"]["lst_path"], mmap_mode="r")
    if ndvi.shape != (pixel_ids.size, T_MONTHS) or lst.shape != (pixel_ids.size, T_MONTHS):
        raise RuntimeError("Cached matrices have unexpected shapes; rebuild cache by rerunning Phase 5e.")
    return pixel_ids, ndvi, lst


def build_used_cohorts(t0_idx: np.ndarray, k_pre: int, k_post: int, min_treated_per_cohort: int) -> np.ndarray:
    min_g = int(k_pre)
    max_g = int((T_MONTHS - 1) - k_post)
    supported = (t0_idx >= 0) & (t0_idx >= min_g) & (t0_idx <= max_g)
    cohorts = np.unique(t0_idx[supported])
    cohorts = cohorts[cohorts >= 0]
    used: list[int] = []
    for g in cohorts:
        n = int(np.sum(supported & (t0_idx == g)))
        if n >= min_treated_per_cohort:
            used.append(int(g))
    return np.array(used, dtype=np.int32)


def two_way_demean_inplace(z: np.ndarray, unit: np.ndarray, time_id: np.ndarray, n_unit: int, n_time: int, iters: int) -> None:
    if z.ndim != 2:
        raise ValueError("z must be 2D")
    unit = unit.astype(np.int32, copy=False)
    time_id = time_id.astype(np.int32, copy=False)

    unit_counts = np.bincount(unit, minlength=n_unit).astype(np.float64, copy=False)
    time_counts = np.bincount(time_id, minlength=n_time).astype(np.float64, copy=False)
    if np.any(unit_counts == 0) or np.any(time_counts == 0):
        raise RuntimeError("Empty FE group encountered in demeaning.")

    for _ in range(int(iters)):
        for j in range(z.shape[1]):
            s = np.bincount(unit, weights=z[:, j].astype(np.float64, copy=False), minlength=n_unit)
            mean = (s / unit_counts).astype(z.dtype, copy=False)
            z[:, j] -= mean[unit]
        for j in range(z.shape[1]):
            s = np.bincount(time_id, weights=z[:, j].astype(np.float64, copy=False), minlength=n_time)
            mean = (s / time_counts).astype(z.dtype, copy=False)
            z[:, j] -= mean[time_id]


def cluster_robust_vcov(x: np.ndarray, y: np.ndarray, cluster: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    OLS with cluster-robust covariance (Arellano) on already-residualized (two-way FE) data.

    Returns (beta, vcov).
    """
    n, k = x.shape
    xtx = x.T @ x
    xty = x.T @ y
    beta = np.linalg.solve(xtx, xty)
    u = y - (x @ beta)

    g = int(cluster.max() + 1)
    s = np.empty((g, k), dtype=np.float64)
    for j in range(k):
        s[:, j] = np.bincount(cluster, weights=x[:, j] * u, minlength=g)
    meat = s.T @ s

    bread_inv = np.linalg.inv(xtx)
    vcov = bread_inv @ meat @ bread_inv

    if g > 1:
        dfc = (g / (g - 1.0)) * ((n - 1.0) / (n - k))
        vcov = vcov * dfc

    return beta, vcov


def plot_bar_effects(
    out_path: Path,
    winter: float,
    winter_se: float,
    summer: float,
    summer_se: float,
    diff: float,
    diff_se: float,
    title: str,
    summer_label: str,
    winter_label: str,
) -> None:
    labels = [f"Winter ({winter_label})", f"Summer ({summer_label})", "Summer − Winter"]
    vals = np.array([winter, summer, diff], dtype=float)
    ses = np.array([winter_se, summer_se, diff_se], dtype=float)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(labels), dtype=float)
    ax.bar(x, vals, color=["#2E86AB", "#F18F01", "#555555"], alpha=0.9)
    ax.errorbar(x, vals, yerr=1.96 * ses, fmt="none", ecolor="black", capsize=4, linewidth=1.5)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylabel("Average post effect on LST (°C)")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> int:
    params = parse_args()
    if not PANEL_FILE.exists():
        raise SystemExit(f"Panel file not found: {PANEL_FILE}")

    t_start = time.time()
    print("[Phase 5e Step 5] Seasonal heterogeneity (stacked cohort regression)")
    print("=" * 78)
    for k, v in asdict(params).items():
        print(f"  - {k}: {v}")

    # Load cached risk set + matrices
    meta = find_riskset_cache_meta(Path(params.cache_dir), params.ndvi_threshold, params.min_green_months)
    pixel_ids, ndvi, lst = load_riskset_matrices(meta)

    # Load treatment times and align
    tt = load_treatment_times(params.treatment_times_tag)
    if tt.shape[0] != pixel_ids.size:
        raise RuntimeError("Treatment times size does not match risk set size.")
    if not np.array_equal(tt["pixel_id"].to_numpy(dtype=np.int64, copy=False), pixel_ids):
        tt = tt.set_index("pixel_id").loc[pixel_ids].reset_index()
    t0_time_idx = tt["t0_time_idx"].to_numpy(dtype=np.int64, copy=False)
    t0_idx = np.where(t0_time_idx >= 0, (t0_time_idx - START_TIME_IDX).astype(np.int32), -1).astype(np.int32, copy=False)

    # Smooth NDVI for above/below control restrictions
    if params.smooth_type == "none":
        ndvi_s = ndvi.astype(np.float32, copy=False)
    elif params.smooth_type == "trailing_mean":
        ndvi_s = trailing_mean(ndvi, params.smooth_window)
    else:
        ndvi_s = centered_mean(ndvi, params.smooth_window)
    above = (ndvi_s > params.ndvi_threshold) & (~np.isnan(ndvi_s))

    # Used cohorts
    used_cohorts = build_used_cohorts(t0_idx, params.k_pre, params.k_post, params.min_treated_per_cohort)
    if used_cohorts.size == 0:
        raise RuntimeError("No cohorts meet min-treated-per-cohort under support constraints.")
    print(f"\nUsed cohorts: {used_cohorts.size} (min treated/cohort={params.min_treated_per_cohort})")

    rng = np.random.default_rng(params.seed)
    L = params.k_pre + params.k_post + 1
    t_grid = np.arange(L, dtype=np.int32)

    # Build stacked long arrays
    y_parts: list[np.ndarray] = []
    unit_parts: list[np.ndarray] = []
    time_parts: list[np.ndarray] = []
    clus_parts: list[np.ndarray] = []
    pos_parts: list[np.ndarray] = []
    treated_parts: list[np.ndarray] = []

    unit_offset = 0
    treated_total = 0
    control_total = 0
    cohort_summaries: list[dict] = []

    for g in used_cohorts.tolist():
        window_start = int(g - params.k_pre)
        window_end = int(g + params.k_post)
        baseline_idx = int(g - 1)

        treated_idx = np.where(t0_idx == g)[0]
        treated_raw = int(treated_idx.size)
        if treated_raw < params.min_treated_per_cohort:
            continue

        treated_kept = int(treated_idx.size)
        if treated_kept == 0:
            continue

        # Control pool (not-yet-treated; future-treated only by default)
        if params.controls_future_treated_only:
            control_pool = np.where((t0_idx > baseline_idx) & (t0_idx != g))[0]
        else:
            control_pool = np.where(((t0_idx < 0) | (t0_idx > baseline_idx)) & (t0_idx != g))[0]

        if params.control_match_pre and params.pre_window > 0:
            pre_start = int(g - params.pre_window)
            if pre_start >= 0:
                pre_cnt = above[control_pool, pre_start:g].sum(axis=1)
                control_pool = control_pool[pre_cnt <= params.pre_max_above]
            else:
                control_pool = control_pool[:0]

        if params.control_below == "baseline":
            control_pool = control_pool[~above[control_pool, baseline_idx]]
        elif params.control_below == "baseline_event":
            control_pool = control_pool[(~above[control_pool, baseline_idx]) & (~above[control_pool, g])]
        elif params.control_below == "full_window":
            control_pool = control_pool[~above[control_pool, window_start : window_end + 1].any(axis=1)]

        if control_pool.size > params.max_controls_per_cohort:
            control_idx = rng.choice(control_pool, size=params.max_controls_per_cohort, replace=False)
        else:
            control_idx = control_pool

        control_kept = int(control_idx.size)
        if control_kept == 0:
            continue

        # Treated observations (stack unit ids 0..treated_kept-1)
        y_t = lst[treated_idx, window_start : window_end + 1]
        mask_t = ~np.isnan(y_t)
        r_t, c_t = np.where(mask_t)
        if r_t.size:
            y_parts.append(y_t[r_t, c_t].astype(np.float32, copy=False))
            time_parts.append((window_start + c_t).astype(np.int16, copy=False))
            unit_parts.append((unit_offset + r_t).astype(np.int32, copy=False))
            clus_parts.append(treated_idx[r_t].astype(np.int32, copy=False))
            pos_parts.append(c_t.astype(np.int16, copy=False))
            treated_parts.append(np.ones(r_t.shape, dtype=np.int8))

        # Control observations (stack unit ids treated_kept..treated_kept+control_kept-1)
        y_c = lst[control_idx, window_start : window_end + 1]
        t0_c = t0_idx[control_idx].astype(np.int32, copy=False)
        eligible = (window_start + t_grid[None, :]) < t0_c[:, None]
        mask_c = (~np.isnan(y_c)) & eligible
        r_c, c_c = np.where(mask_c)
        if r_c.size:
            y_parts.append(y_c[r_c, c_c].astype(np.float32, copy=False))
            time_parts.append((window_start + c_c).astype(np.int16, copy=False))
            unit_parts.append((unit_offset + treated_kept + r_c).astype(np.int32, copy=False))
            clus_parts.append(control_idx[r_c].astype(np.int32, copy=False))
            pos_parts.append(c_c.astype(np.int16, copy=False))
            treated_parts.append(np.zeros(r_c.shape, dtype=np.int8))

        unit_offset += treated_kept + control_kept
        treated_total += treated_kept
        control_total += control_kept
        cohort_summaries.append(
            {
                "cohort_t0": int(g),
                "treated_raw": treated_raw,
                "treated_kept": treated_kept,
                "controls_kept": control_kept,
            }
        )

    if not y_parts:
        raise RuntimeError("Stacked dataset is empty after filters.")

    y = np.concatenate(y_parts).astype(np.float32, copy=False)
    unit = np.concatenate(unit_parts).astype(np.int32, copy=False)
    time_id = np.concatenate(time_parts).astype(np.int16, copy=False)  # panel t index (0..T-1)
    clus = np.concatenate(clus_parts).astype(np.int32, copy=False)
    pos = np.concatenate(pos_parts).astype(np.int16, copy=False)
    treated = np.concatenate(treated_parts).astype(np.int8, copy=False)

    n_obs = int(y.size)
    print("\nStacked dataset (pre-filter):")
    print(f"  - obs: {n_obs:,}")
    print(f"  - treated units (stack): {treated_total:,}")
    print(f"  - control units (stack): {control_total:,} (max per cohort={params.max_controls_per_cohort})")
    print(f"  - stack units total: {int(unit_offset):,}")

    # Season + post indicators
    k = (pos.astype(np.int32, copy=False) - int(params.k_pre)).astype(np.int16, copy=False)
    post = (k >= 0)
    t_moy = t_to_month_of_year()
    moy = t_moy[time_id.astype(np.int32, copy=False)]

    summer_months_zero = np.array([m - 1 for m in params.summer_months], dtype=np.int16)
    winter_months_zero = np.array([m - 1 for m in params.winter_months], dtype=np.int16)
    is_summer = np.isin(moy, summer_months_zero)
    is_winter = np.isin(moy, winter_months_zero)
    keep = is_summer | is_winter

    # Filter to Summer/Winter months only (per user definition)
    y = y[keep]
    unit = unit[keep]
    time_id = time_id[keep]
    clus = clus[keep]
    treated = treated[keep]
    post = post[keep]
    is_summer = is_summer[keep]

    # Compress FE groups after filtering (avoid empty bins in demeaning)
    unit_unique, unit_code = np.unique(unit, return_inverse=True)
    time_unique, time_code = np.unique(time_id, return_inverse=True)
    clus_unique, clus_code = np.unique(clus, return_inverse=True)

    unit_code = unit_code.astype(np.int32, copy=False)
    time_code = time_code.astype(np.int32, copy=False)
    clus_code = clus_code.astype(np.int32, copy=False)

    n_unit = int(unit_unique.size)
    n_time = int(time_unique.size)
    n_clust = int(clus_unique.size)
    print("\nFiltered to Summer/Winter months:")
    print(f"  - obs: {int(y.size):,}")
    print(f"  - unit FE groups: {n_unit:,}")
    print(f"  - time FE groups: {n_time:,}")
    print(f"  - clusters (pixels): {n_clust:,}")

    # Design matrix (3 regressors): treated*post, treated*post*summer, treated*summer
    tr = treated.astype(np.float32, copy=False)
    po = post.astype(np.float32, copy=False)
    su = is_summer.astype(np.float32, copy=False)

    x_post = tr * po
    x_post_summer = tr * po * su
    x_treated_summer = tr * su
    X = np.column_stack([x_post, x_post_summer, x_treated_summer]).astype(np.float32, copy=False)

    # Within transform (two-way FE)
    print("\nDemeaning (two-way FE)...")
    t_dm = time.time()
    Z = np.concatenate([y[:, None], X], axis=1)  # float32
    two_way_demean_inplace(Z, unit_code, time_code, n_unit=n_unit, n_time=n_time, iters=params.max_iter_demean)
    print(f"  Done ({time.time() - t_dm:.1f}s)")

    y_tilde = Z[:, 0].astype(np.float64, copy=False)
    X_tilde = Z[:, 1:].astype(np.float64, copy=False)

    # OLS + cluster robust vcov
    print("\nOLS + clustered SE (by pixel)...")
    t_reg = time.time()
    beta, vcov = cluster_robust_vcov(X_tilde, y_tilde, clus_code)
    se = np.sqrt(np.diag(vcov))
    print(f"  Done ({time.time() - t_reg:.1f}s)")

    b_post = float(beta[0])
    b_post_summer = float(beta[1])
    b_treated_summer = float(beta[2])
    se_post = float(se[0])
    se_post_summer = float(se[1])
    se_treated_summer = float(se[2])

    # Linear combinations
    b_winter = b_post
    b_summer = b_post + b_post_summer
    var_summer = vcov[0, 0] + vcov[1, 1] + 2.0 * vcov[0, 1]
    se_summer = float(np.sqrt(max(var_summer, 0.0)))

    # Output
    tag_suffix = f"_{params.tag}" if params.tag else ""
    fig_path = FIGS_DIR / f"phase5e_step5_seasonal_heterogeneity{tag_suffix}.png"
    summer_label = month_label(params.summer_months)
    winter_label = month_label(params.winter_months)
    title = (
        "Seasonal heterogeneity in the direct event-study sample\n"
        f"Summer={summer_label}; Winter={winter_label} (post effect in °C)"
    )
    plot_bar_effects(
        fig_path,
        winter=b_winter,
        winter_se=se_post,
        summer=b_summer,
        summer_se=se_summer,
        diff=b_post_summer,
        diff_se=se_post_summer,
        title=title,
        summer_label=summer_label,
        winter_label=winter_label,
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": "5e",
        "step": "step5_seasonal_heterogeneity",
        "design": {
            "ndvi_threshold": params.ndvi_threshold,
            "min_green_months": params.min_green_months,
            "smooth_type": params.smooth_type,
            "smooth_window": params.smooth_window,
            "k_pre": params.k_pre,
            "k_post": params.k_post,
            "pre_window": params.pre_window,
            "pre_max_above": params.pre_max_above,
            "control_below": params.control_below,
            "control_match_pre": params.control_match_pre,
            "controls_future_treated_only": params.controls_future_treated_only,
            "min_treated_per_cohort": params.min_treated_per_cohort,
            "max_controls_per_cohort": params.max_controls_per_cohort,
            "seed": params.seed,
            "treatment_times_tag": params.treatment_times_tag,
            "season_definition": {
                "summer": [MONTH_NAMES[m] for m in params.summer_months],
                "winter": [MONTH_NAMES[m] for m in params.winter_months],
            },
            "max_iter_demean": params.max_iter_demean,
        },
        "data": {
            "panel_file": str(PANEL_FILE),
            "riskset_cache_key": meta.get("cache_key"),
            "used_cohorts": int(used_cohorts.size),
            "treated_units_stack": int(treated_total),
            "control_units_stack": int(control_total),
            "obs_summer_winter": int(y.size),
            "unit_fe_groups": int(n_unit),
            "time_fe_groups": int(n_time),
            "clusters": int(n_clust),
        },
        "results": {
            "beta": {
                "post_winter": b_winter,
                "post_summer": b_summer,
                "summer_minus_winter": b_post_summer,
                "treated_summer_level": b_treated_summer,
            },
            "se": {
                "post_winter": se_post,
                "post_summer": se_summer,
                "summer_minus_winter": se_post_summer,
                "treated_summer_level": se_treated_summer,
            },
        },
        "artifacts": {"figure": str(fig_path)},
        "execution_time_seconds": float(time.time() - t_start),
    }

    report_path = REPORT_DIR / f"phase5e_step5_seasonal_heterogeneity_report{tag_suffix}.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\n[ok] Figure: {fig_path}")
    print(f"[ok] Report: {report_path}")
    print(f"Done in {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
