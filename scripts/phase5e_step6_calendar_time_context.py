#!/usr/bin/env python3
"""
Phase 5e - Step 6: calendar-time context plots (requested).

Recreate calendar-time NDVI/LST context plots for:
  (i) ever-green universe (Phase 5e risk set),
  (ii) Phase 5e treated sample used in the baseline estimator (min cohort size + full window support),
  (iii) Phase 5e controls (sampled not-yet-treated future-treated controls per cohort; union across cohorts).

Plots:
  - Month-of-year averages (NDVI and LST) with Summer/Winter shading
  - Full time series (Apr 2013 .. Dec 2024) with Summer/Winter shading

Season definition (per project):
  - Summer = May–Sep
  - Winter = Dec–Feb
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).parent.parent / "reports" / "cache" / "matplotlib"),
)

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_DIR = Path(__file__).parent.parent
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

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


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
    treatment_times_tag: str
    tag: str
    cache_dir: str
    chunk_rows: int
    controls_exclude_treated: bool


def parse_args() -> Params:
    p = argparse.ArgumentParser(description="Phase 5e Step 6: calendar-time NDVI/LST context plots")
    p.add_argument("--ndvi-threshold", type=float, default=0.2)
    p.add_argument("--min-green-months", type=int, default=3)
    p.add_argument(
        "--smooth-type",
        type=str,
        default="centered_mean",
        choices=["none", "trailing_mean", "centered_mean"],
        help="NDVI smoothing used for control eligibility restrictions (matches Phase 5e baseline).",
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
    p.add_argument("--max-controls-per-cohort", type=int, default=5000)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument(
        "--treatment-times-tag",
        type=str,
        default="final",
        help="Tag used to load `reports/phase5e_treatment_times_extensive_<tag>.parquet`.",
    )
    p.add_argument("--tag", type=str, default="step6_calendar_time")
    p.add_argument("--cache-dir", type=str, default=str(CACHE_DIR_DEFAULT))
    p.add_argument(
        "--chunk-rows",
        type=int,
        default=50000,
        help="Chunk size for aggregation over large pixel sets (default: 50,000).",
    )
    p.add_argument(
        "--keep-control-overlap-with-treated",
        action="store_true",
        help="Allow pixels to be in both treated and control sets in the context plots (default: exclude overlap).",
    )

    a = p.parse_args()
    if a.smooth_type == "centered_mean" and (int(a.smooth_window) % 2 == 0):
        raise SystemExit("--smooth-window must be odd for --smooth-type centered_mean")
    if int(a.k_pre) < 1 or int(a.k_post) < 1:
        raise SystemExit("--k-pre and --k-post must be >= 1")
    if int(a.max_controls_per_cohort) < 100:
        raise SystemExit("--max-controls-per-cohort should be >= 100")
    if int(a.chunk_rows) < 1000:
        raise SystemExit("--chunk-rows should be >= 1000")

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
        treatment_times_tag=str(a.treatment_times_tag).strip(),
        tag=str(a.tag).strip(),
        cache_dir=str(a.cache_dir),
        chunk_rows=int(a.chunk_rows),
        controls_exclude_treated=not bool(a.keep_control_overlap_with_treated),
    )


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


def month_of_year_for_t() -> np.ndarray:
    time_idx = START_TIME_IDX + np.arange(T_MONTHS, dtype=np.int32)
    return (((time_idx - 1) % 12) + 1).astype(np.int16, copy=False)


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


def sum_count_by_time(arr: np.ndarray, rows: np.ndarray | None, chunk_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Aggregate SUM and COUNT(non-missing) over pixels for each time column t.
    Returns:
      - sum_t: float64, shape (T_MONTHS,)
      - cnt_t: int64, shape (T_MONTHS,)
    """
    n = arr.shape[0] if rows is None else int(rows.size)
    if n == 0:
        return np.zeros((T_MONTHS,), dtype=np.float64), np.zeros((T_MONTHS,), dtype=np.int64)

    sum_t = np.zeros((T_MONTHS,), dtype=np.float64)
    cnt_t = np.zeros((T_MONTHS,), dtype=np.int64)

    if rows is None:
        # Fast path: contiguous row blocks
        for start in range(0, arr.shape[0], chunk_rows):
            chunk = arr[start : start + chunk_rows, :]
            mask = ~np.isnan(chunk)
            cnt_t += mask.sum(axis=0, dtype=np.int64)
            chunk_filled = np.nan_to_num(chunk, nan=0.0)
            sum_t += chunk_filled.sum(axis=0, dtype=np.float64)
        return sum_t, cnt_t

    # Indexed path
    for start in range(0, rows.size, chunk_rows):
        idx = rows[start : start + chunk_rows]
        chunk = arr[idx, :]
        mask = ~np.isnan(chunk)
        cnt_t += mask.sum(axis=0, dtype=np.int64)
        chunk_filled = np.nan_to_num(chunk, nan=0.0)
        sum_t += chunk_filled.sum(axis=0, dtype=np.float64)
    return sum_t, cnt_t


def sum_count_by_time_complete_case(
    ndvi: np.ndarray, lst: np.ndarray, rows: np.ndarray | None, chunk_rows: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate SUM(NDVI), SUM(LST), and COUNT where *both* NDVI and LST are non-missing
    (complete cases), by time column t.

    Returns:
      - sum_ndvi_t: float64, shape (T_MONTHS,)
      - sum_lst_t: float64, shape (T_MONTHS,)
      - cnt_t: int64, shape (T_MONTHS,)
    """
    if ndvi.shape != lst.shape:
        raise ValueError("ndvi and lst matrices must have the same shape")

    n = ndvi.shape[0] if rows is None else int(rows.size)
    if n == 0:
        zf = np.zeros((T_MONTHS,), dtype=np.float64)
        zi = np.zeros((T_MONTHS,), dtype=np.int64)
        return zf.copy(), zf.copy(), zi

    sum_ndvi_t = np.zeros((T_MONTHS,), dtype=np.float64)
    sum_lst_t = np.zeros((T_MONTHS,), dtype=np.float64)
    cnt_t = np.zeros((T_MONTHS,), dtype=np.int64)

    def process_chunk(ndvi_chunk: np.ndarray, lst_chunk: np.ndarray) -> None:
        ndvi_ok = ~np.isnan(ndvi_chunk)
        lst_ok = ~np.isnan(lst_chunk)
        ok = ndvi_ok & lst_ok
        cnt_t[:] += ok.sum(axis=0, dtype=np.int64)

        ndvi_filled = np.nan_to_num(ndvi_chunk, nan=0.0)
        ndvi_filled[~lst_ok] = 0.0
        sum_ndvi_t[:] += ndvi_filled.sum(axis=0, dtype=np.float64)

        lst_filled = np.nan_to_num(lst_chunk, nan=0.0)
        lst_filled[~ndvi_ok] = 0.0
        sum_lst_t[:] += lst_filled.sum(axis=0, dtype=np.float64)

    if rows is None:
        for start in range(0, ndvi.shape[0], chunk_rows):
            process_chunk(ndvi[start : start + chunk_rows, :], lst[start : start + chunk_rows, :])
        return sum_ndvi_t, sum_lst_t, cnt_t

    for start in range(0, rows.size, chunk_rows):
        idx = rows[start : start + chunk_rows]
        process_chunk(ndvi[idx, :], lst[idx, :])
    return sum_ndvi_t, sum_lst_t, cnt_t


def mean_from_sum_count(sum_t: np.ndarray, cnt_t: np.ndarray) -> np.ndarray:
    mean = np.full_like(sum_t, np.nan, dtype=np.float64)
    ok = cnt_t > 0
    mean[ok] = sum_t[ok] / cnt_t[ok]
    return mean


def month_of_year_mean(sum_t: np.ndarray, cnt_t: np.ndarray, moy: np.ndarray) -> np.ndarray:
    out = np.full((12,), np.nan, dtype=np.float64)
    for m in range(1, 13):
        mask = moy == m
        s = float(sum_t[mask].sum(dtype=np.float64))
        c = int(cnt_t[mask].sum(dtype=np.int64))
        if c > 0:
            out[m - 1] = s / c
    return out


def shade_month_of_year(ax: plt.Axes) -> None:
    # Summer: May..Sep (5..9)
    ax.axvspan(4.5, 9.5, color="#FFA726", alpha=0.10, zorder=0)
    # Winter: Dec..Feb (12,1,2) => [0.5,2.5] and [11.5,12.5]
    ax.axvspan(0.5, 2.5, color="#64B5F6", alpha=0.10, zorder=0)
    ax.axvspan(11.5, 12.5, color="#64B5F6", alpha=0.10, zorder=0)


def shade_time_series(ax: plt.Axes, start: pd.Timestamp, end: pd.Timestamp) -> None:
    # Shade Summer (May..Sep) and Winter (Dec..Feb)
    for y in range(START_YEAR, END_YEAR + 1):
        summer_start = pd.Timestamp(y, 5, 1)
        summer_end = pd.Timestamp(y, 10, 1)  # exclusive
        if summer_end >= start and summer_start <= end:
            ax.axvspan(max(summer_start, start), min(summer_end, end), color="#FFA726", alpha=0.06, zorder=0)

        winter_start = pd.Timestamp(y, 12, 1)
        winter_end = pd.Timestamp(y + 1, 3, 1)  # exclusive
        if winter_end >= start and winter_start <= end:
            ax.axvspan(max(winter_start, start), min(winter_end, end), color="#64B5F6", alpha=0.06, zorder=0)


def plot_monthly_averages(
    path: Path,
    moy_mean_ndvi: dict[str, np.ndarray],
    moy_mean_lst: dict[str, np.ndarray],
    group_sizes: dict[str, int],
) -> None:
    x = np.arange(1, 13, dtype=np.int16)
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

    colors = {"ever_green": "#212121", "treated": "#2E7D32", "controls": "#EF6C00"}
    labels = {
        "ever_green": f"Ever-green risk set (n={group_sizes['ever_green']:,})",
        "treated": f"Treated sample (n={group_sizes['treated']:,})",
        "controls": f"Controls sample (n={group_sizes['controls']:,})",
    }

    # NDVI
    ax = axes[0]
    shade_month_of_year(ax)
    for k in ["ever_green", "treated", "controls"]:
        ax.plot(x, moy_mean_ndvi[k], "o-", lw=2.0, ms=5, color=colors[k], label=labels[k], alpha=0.9)
    ax.set_ylabel("Mean NDVI", fontsize=12)
    ax.set_title("Calendar-month-of-year averages (2013–2024)\nSummer=May–Sep; Winter=Dec–Feb", fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)

    # LST
    ax2 = axes[1]
    shade_month_of_year(ax2)
    for k in ["ever_green", "treated", "controls"]:
        ax2.plot(x, moy_mean_lst[k], "s--", lw=2.0, ms=5, color=colors[k], label=labels[k], alpha=0.9)
    ax2.set_ylabel("Mean LST (°C)", fontsize=12)
    ax2.set_xlabel("Month", fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(MONTH_NAMES, fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_time_series(
    path: Path,
    dates: pd.DatetimeIndex,
    mean_ndvi_t: dict[str, np.ndarray],
    mean_lst_t: dict[str, np.ndarray],
    group_sizes: dict[str, int],
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
    colors = {"ever_green": "#212121", "treated": "#2E7D32", "controls": "#EF6C00"}
    labels = {
        "ever_green": f"Ever-green risk set (n={group_sizes['ever_green']:,})",
        "treated": f"Treated sample (n={group_sizes['treated']:,})",
        "controls": f"Controls sample (n={group_sizes['controls']:,})",
    }

    start = pd.Timestamp(dates.min())
    end = pd.Timestamp(dates.max()) + pd.offsets.MonthBegin(1)

    # NDVI
    ax = axes[0]
    shade_time_series(ax, start, end)
    for k in ["ever_green", "treated", "controls"]:
        ax.plot(dates, mean_ndvi_t[k], "-", lw=1.6, color=colors[k], label=labels[k], alpha=0.9)
    ax.set_ylabel("Mean NDVI", fontsize=12)
    ax.set_title("Calendar-time series (Apr 2013–Dec 2024)\nSummer=May–Sep; Winter=Dec–Feb", fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)

    # LST
    ax2 = axes[1]
    shade_time_series(ax2, start, end)
    for k in ["ever_green", "treated", "controls"]:
        ax2.plot(dates, mean_lst_t[k], "-", lw=1.6, color=colors[k], label=labels[k], alpha=0.9)
    ax2.set_ylabel("Mean LST (°C)", fontsize=12)
    ax2.set_xlabel("Date", fontsize=12)
    ax2.grid(True, alpha=0.3)

    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[1, 7]))

    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> int:
    params = parse_args()
    t0 = time.time()
    print("[Phase 5e Step 6] Calendar-time context plots")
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

    # Cohorts used in baseline estimator
    used_cohorts = build_used_cohorts(t0_idx, params.k_pre, params.k_post, params.min_treated_per_cohort)
    if used_cohorts.size == 0:
        raise RuntimeError("No cohorts meet min-treated-per-cohort under support constraints.")
    treated_idx = np.where(np.isin(t0_idx, used_cohorts))[0].astype(np.int32, copy=False)
    print(f"\nUsed cohorts: {used_cohorts.size}  |  treated pixels (used): {treated_idx.size:,}")

    # Controls set (sampled not-yet-treated future-treated controls per cohort, union)
    if params.smooth_type == "none":
        ndvi_s = ndvi.astype(np.float32, copy=False)
    elif params.smooth_type == "trailing_mean":
        ndvi_s = trailing_mean(ndvi, params.smooth_window)
    else:
        ndvi_s = centered_mean(ndvi, params.smooth_window)
    above = (ndvi_s > params.ndvi_threshold) & (~np.isnan(ndvi_s))

    rng = np.random.default_rng(params.seed)
    controls_all: list[np.ndarray] = []
    for g in used_cohorts.tolist():
        window_start = int(g - params.k_pre)
        window_end = int(g + params.k_post)
        baseline_idx = int(g - 1)

        # Control pool (not-yet-treated; future-treated only by default)
        if params.controls_future_treated_only:
            control_pool = np.where((t0_idx > baseline_idx) & (t0_idx != g))[0]
        else:
            control_pool = np.where(((t0_idx < 0) | (t0_idx > baseline_idx)) & (t0_idx != g))[0]

        # Match pre-window guard
        if params.control_match_pre and params.pre_window > 0:
            pre_start = int(g - params.pre_window)
            if pre_start >= 0:
                pre_cnt = above[control_pool, pre_start:g].sum(axis=1)
                control_pool = control_pool[pre_cnt <= params.pre_max_above]
            else:
                control_pool = control_pool[:0]

        # Below-threshold restrictions
        if params.control_below == "baseline":
            control_pool = control_pool[~above[control_pool, baseline_idx]]
        elif params.control_below == "baseline_event":
            control_pool = control_pool[(~above[control_pool, baseline_idx]) & (~above[control_pool, g])]
        elif params.control_below == "full_window":
            control_pool = control_pool[~above[control_pool, window_start : window_end + 1].any(axis=1)]

        if control_pool.size == 0:
            continue
        if control_pool.size > params.max_controls_per_cohort:
            control_idx = rng.choice(control_pool, size=params.max_controls_per_cohort, replace=False)
        else:
            control_idx = control_pool
        controls_all.append(control_idx.astype(np.int32, copy=False))

    if not controls_all:
        raise RuntimeError("No controls selected under the given control restrictions.")
    controls_idx = np.unique(np.concatenate(controls_all)).astype(np.int32, copy=False)

    overlap = np.intersect1d(treated_idx, controls_idx).size
    if params.controls_exclude_treated and overlap:
        treated_set = np.zeros((pixel_ids.size,), dtype=bool)
        treated_set[treated_idx] = True
        controls_idx = controls_idx[~treated_set[controls_idx]]

    print(f"Controls pixels (unique, before overlap drop): {int(np.unique(np.concatenate(controls_all)).size):,}")
    print(f"Overlap treated∩controls: {overlap:,}")
    print(f"Controls pixels (used in plots): {controls_idx.size:,}")

    # Aggregations (sum/count) by time
    groups = {
        "ever_green": None,
        "treated": treated_idx,
        "controls": controls_idx,
    }

    moy = month_of_year_for_t()
    dates = pd.date_range(f"{START_YEAR:04d}-{START_MONTH:02d}-01", periods=T_MONTHS, freq="MS")

    sum_ndvi_t: dict[str, np.ndarray] = {}
    cnt_ndvi_t: dict[str, np.ndarray] = {}
    sum_lst_t: dict[str, np.ndarray] = {}
    cnt_lst_t: dict[str, np.ndarray] = {}

    for name, rows in groups.items():
        print(f"\nAggregating: {name} ...")
        s_ndvi, s_lst, c = sum_count_by_time_complete_case(ndvi, lst, rows, chunk_rows=params.chunk_rows)
        sum_ndvi_t[name], cnt_ndvi_t[name] = s_ndvi, c
        sum_lst_t[name], cnt_lst_t[name] = s_lst, c

    mean_ndvi_t = {k: mean_from_sum_count(sum_ndvi_t[k], cnt_ndvi_t[k]) for k in groups.keys()}
    mean_lst_t = {k: mean_from_sum_count(sum_lst_t[k], cnt_lst_t[k]) for k in groups.keys()}

    moy_mean_ndvi = {k: month_of_year_mean(sum_ndvi_t[k], cnt_ndvi_t[k], moy) for k in groups.keys()}
    moy_mean_lst = {k: month_of_year_mean(sum_lst_t[k], cnt_lst_t[k], moy) for k in groups.keys()}

    # Plots
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    tag_suffix = f"_{params.tag}" if params.tag else ""
    fig_monthly = FIGS_DIR / f"phase5e_step6_calendar_time_monthly_averages{tag_suffix}.png"
    fig_ts = FIGS_DIR / f"phase5e_step6_calendar_time_timeseries{tag_suffix}.png"

    group_sizes = {"ever_green": int(pixel_ids.size), "treated": int(treated_idx.size), "controls": int(controls_idx.size)}
    plot_monthly_averages(fig_monthly, moy_mean_ndvi, moy_mean_lst, group_sizes)
    plot_time_series(fig_ts, dates, mean_ndvi_t, mean_lst_t, group_sizes)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": "5e",
        "step": "step6_calendar_time_context",
        "design": {
            **{k: v for k, v in asdict(params).items() if k not in {"cache_dir", "tag"}},
            "season_definition": {"summer": ["May", "Jun", "Jul", "Aug", "Sep"], "winter": ["Dec", "Jan", "Feb"]},
        },
        "data": {
            "riskset_cache_key": meta.get("cache_key"),
            "riskset_pixels": int(pixel_ids.size),
            "used_cohorts": int(used_cohorts.size),
            "treated_pixels": int(treated_idx.size),
            "controls_pixels": int(controls_idx.size),
            "treated_controls_overlap": int(overlap),
        },
        "artifacts": {"monthly_averages_figure": str(fig_monthly), "timeseries_figure": str(fig_ts)},
        "execution_time_seconds": float(time.time() - t0),
    }
    report_path = REPORT_DIR / f"phase5e_step6_calendar_time_context_report{tag_suffix}.json"
    report_path.write_text(json.dumps(report, indent=2))

    print(f"\n[ok] Figure: {fig_monthly}")
    print(f"[ok] Figure: {fig_ts}")
    print(f"[ok] Report: {report_path}")
    print(f"Done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
