#!/usr/bin/env python3
"""
Phase 5e diagnostics (Step 1): credibility / pre-trends + LULC validation.

This script is intended to be run *after* `phase5e_event_study_extensive.py` and uses:
  - the Phase 5e report JSON (design parameters)
  - the Phase 5e treatment times parquet (pixel_id -> t0_time_idx, for the ever-green risk set)
  - cached NDVI/LST matrices for the same ever-green risk set

Outputs (by default, with --tag TAG):
  - reports/Figs/phase5e_pretrends_ndvi_lst_TAG.png
  - reports/phase5e_pretrends_validation_summary_TAG.json
  - reports/phase5e_lulc_validation_summary_TAG.json
  - reports/phase5e_lulc_spotcheck_TAG.csv
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).parent.parent / "reports" / "cache" / "matplotlib"),
)

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_DIR = Path(__file__).parent.parent
DATA_DIR = REPO_DIR / "data" / "analysis"
PANEL_FILE = DATA_DIR / "panel_enriched.parquet"
LULC_FILE = REPO_DIR / "data" / "context" / "lulc_all.parquet"
COORDS_FILE = DATA_DIR / "coordinates.parquet"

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

LULC_LABELS = {1: "Desert", 2: "Urban", 3: "Vegetation", 4: "Water"}
LULC_SNAPSHOT_YEARS = [2013, 2017, 2021, 2024]


@dataclass(frozen=True)
class Phase5eDesign:
    tag: str
    ndvi_threshold: float
    min_green_months: int
    smooth_type: str
    smooth_window: int
    persistence_m: int
    pre_window: int
    pre_max_above: int
    k_pre: int
    k_post: int
    baseline_type: str
    control_type: str
    control_below: str
    control_match_pre: bool
    controls_future_treated_only: bool
    outcome_type: str
    report_cohorts_used: int | None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 5e Step 1 diagnostics: pre-trends + LULC validation")
    p.add_argument("--tag", type=str, default="final", help="Tag suffix used for Phase 5e artifacts (default: final)")
    p.add_argument(
        "--cache-dir",
        type=str,
        default=str(CACHE_DIR_DEFAULT),
        help="Cache dir containing riskset_*.json/.npy artifacts (default: reports/cache/phase5e)",
    )
    p.add_argument(
        "--min-treated-per-cohort",
        type=int,
        default=200,
        help="Cohort-size filter used in the event study (default: 200, should match the Phase 5e run)",
    )
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--spotcheck-n", type=int, default=25, help="Number of treated pixels to include in the spot-check CSV")
    return p.parse_args()


def load_phase5e_design(tag: str) -> Phase5eDesign:
    report_path = REPORT_DIR / f"phase5e_event_study_extensive_report_{tag}.json"
    if not report_path.exists():
        # Backwards-compatible: no tag suffix
        if tag == "" and (REPORT_DIR / "phase5e_event_study_extensive_report.json").exists():
            report_path = REPORT_DIR / "phase5e_event_study_extensive_report.json"
        else:
            raise FileNotFoundError(f"Phase 5e report not found: {report_path}")

    report = json.loads(report_path.read_text())
    risk = report["design"]["risk_set"]
    timing = report["design"]["treatment_timing"]
    window = report["design"]["event_window"]
    controls = report["design"]["controls"]

    # Newer Phase 5e reports include an explicit outcome block; older ones do not.
    outcome = report["design"].get("outcome")
    if outcome is None:
        outcome_type = "lst"
        # Old format uses `reference_k`; reference_k=-1 implies baseline=k=-1.
        baseline_type = "k_-1" if int(window.get("reference_k", -1)) == -1 else "k_-1"
    else:
        outcome_type = str(outcome.get("type", "lst"))
        baseline_type = str(outcome.get("baseline_type", "k_-1"))

    return Phase5eDesign(
        tag=tag,
        ndvi_threshold=float(risk["ndvi_threshold"]),
        min_green_months=int(risk["min_green_months"]),
        smooth_type=str(timing["smooth_type"]),
        smooth_window=int(timing["smooth_window"]),
        persistence_m=int(timing["persistence_m"]),
        pre_window=int(timing.get("pre_window", 0)),
        pre_max_above=int(timing.get("pre_max_above", 0)),
        k_pre=int(window["k_pre"]),
        k_post=int(window["k_post"]),
        baseline_type=baseline_type,
        control_type=str(controls["type"]),
        control_below=str(controls.get("control_below", "none")),
        control_match_pre=bool(controls.get("control_match_pre", True)),
        controls_future_treated_only=bool(controls.get("controls_future_treated_only", True)),
        outcome_type=outcome_type,
        report_cohorts_used=int(report["data"].get("cohorts_used")) if report.get("data", {}).get("cohorts_used") else None,
    )


def find_riskset_cache_meta(
    cache_dir: Path, ndvi_threshold: float, min_green_months: int, test_pixels: int | None = None
) -> dict:
    metas = sorted(cache_dir.glob("riskset_*.json"))
    for mp in metas:
        meta = json.loads(mp.read_text())
        rs = meta.get("risk_set", {})
        if (
            float(rs.get("ndvi_threshold")) == float(ndvi_threshold)
            and int(rs.get("min_green_months")) == int(min_green_months)
            and rs.get("test_pixels", None) == test_pixels
        ):
            return meta
    raise FileNotFoundError(
        "No matching Phase 5e risk-set cache found. "
        f"Looked in {cache_dir} for ndvi_threshold={ndvi_threshold}, min_green_months={min_green_months}, test_pixels={test_pixels}."
    )


def load_riskset_matrices(meta: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pix = np.load(meta["artifacts"]["pixel_ids_path"], mmap_mode="r").astype(np.int64, copy=False)
    ndvi = np.load(meta["artifacts"]["ndvi_path"], mmap_mode="r")
    lst = np.load(meta["artifacts"]["lst_path"], mmap_mode="r")
    if ndvi.shape != (pix.size, T_MONTHS) or lst.shape != (pix.size, T_MONTHS):
        raise RuntimeError("Cached matrices have unexpected shapes; rebuild cache by rerunning Phase 5e.")
    return pix, ndvi, lst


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
        return ndvi.astype(np.float32, copy=False)
    if smooth_type == "trailing_mean":
        return trailing_mean(ndvi, smooth_window)
    if smooth_type == "centered_mean":
        if smooth_window % 2 == 0:
            raise ValueError("centered_mean requires an odd window")
        return centered_mean(ndvi, smooth_window)
    raise ValueError(f"Unknown smooth_type: {smooth_type}")


def time_idx_to_year_month(time_idx: int) -> tuple[int, int]:
    year = (time_idx - 1) // 12
    month = ((time_idx - 1) % 12) + 1
    return int(year), int(month)


def load_treatment_times(tag: str) -> pd.DataFrame:
    p = REPORT_DIR / f"phase5e_treatment_times_extensive_{tag}.parquet"
    if not p.exists():
        if tag == "" and (REPORT_DIR / "phase5e_treatment_times_extensive.parquet").exists():
            p = REPORT_DIR / "phase5e_treatment_times_extensive.parquet"
        else:
            raise FileNotFoundError(f"Treatment times parquet not found: {p}")
    return pd.read_parquet(p)[["pixel_id", "t0_time_idx"]]


def cohort_set_from_t0_idx(
    t0_idx: np.ndarray,
    supported: np.ndarray,
    min_treated_per_cohort: int,
) -> tuple[np.ndarray, np.ndarray]:
    cohorts_supported = np.unique(t0_idx[supported])
    cohorts_supported = cohorts_supported[cohorts_supported >= 0]
    used = []
    for g in cohorts_supported:
        n = int(np.sum(supported & (t0_idx == g)))
        if n >= min_treated_per_cohort:
            used.append(int(g))
    return cohorts_supported.astype(np.int32, copy=False), np.array(used, dtype=np.int32)


def baseline_vector(y_win: np.ndarray, baseline_pos: int, baseline_type: str, k_pre: int) -> np.ndarray:
    if baseline_type == "k_-1":
        return y_win[:, baseline_pos]
    if baseline_type == "mean_pre":
        # mean over k=-k_pre..-1 corresponds to columns [0 .. baseline_pos]
        pre = y_win[:, : baseline_pos + 1]
        return np.nanmean(pre, axis=1)
    raise ValueError(f"Unknown baseline_type: {baseline_type}")


def mean_with_mask(x: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Column-wise mean with a boolean mask (same shape as x).

    Returns (mean, count).
    """
    valid = mask & np.isfinite(x)
    n = valid.sum(axis=0).astype(np.float64)
    s = np.where(valid, x, 0.0).sum(axis=0, dtype=np.float64)
    mu = np.full(s.shape, np.nan, dtype=np.float64)
    np.divide(s, n, out=mu, where=n > 0)
    return mu.astype(np.float64, copy=False), n


def compute_event_time_trajectories(
    design: Phase5eDesign,
    ndvi_s: np.ndarray,
    lst: np.ndarray,
    t0_idx: np.ndarray,
    used_cohorts: np.ndarray,
) -> dict:
    if design.control_type != "not_yet_treated":
        raise NotImplementedError("This diagnostic currently supports control_type=not_yet_treated only.")
    if design.outcome_type != "lst":
        raise NotImplementedError("This diagnostic currently supports outcome=lst only.")

    k_vals = np.arange(-design.k_pre, design.k_post + 1, dtype=np.int32)
    l = int(k_vals.size)

    # Weighted (by treated non-missing counts) cohort averages
    t_ndvi_num = np.zeros(l, dtype=np.float64)
    t_ndvi_den = np.zeros(l, dtype=np.float64)
    c_ndvi_num = np.zeros(l, dtype=np.float64)
    c_ndvi_den = np.zeros(l, dtype=np.float64)

    t_lst_num = np.zeros(l, dtype=np.float64)
    t_lst_den = np.zeros(l, dtype=np.float64)
    c_lst_num = np.zeros(l, dtype=np.float64)
    c_lst_den = np.zeros(l, dtype=np.float64)

    t_dlst_num = np.zeros(l, dtype=np.float64)
    t_dlst_den = np.zeros(l, dtype=np.float64)
    c_dlst_num = np.zeros(l, dtype=np.float64)
    c_dlst_den = np.zeros(l, dtype=np.float64)

    above = (ndvi_s > design.ndvi_threshold) & (~np.isnan(ndvi_s))

    for g in used_cohorts.tolist():
        treated_idx = np.where(t0_idx == g)[0]
        if treated_idx.size == 0:
            continue

        window_start = int(g - design.k_pre)
        window_end = int(g + design.k_post)
        baseline_idx = int(g - 1)
        baseline_pos = int(baseline_idx - window_start)

        # Controls: future-treated only by default; must be untreated at baseline
        if design.controls_future_treated_only:
            control_pool = np.where((t0_idx > baseline_idx) & (t0_idx != g))[0]
        else:
            control_pool = np.where(((t0_idx < 0) | (t0_idx > baseline_idx)) & (t0_idx != g))[0]

        if design.control_match_pre and design.pre_window > 0:
            pre_start = int(g - design.pre_window)
            if pre_start >= 0:
                pre_cnt = above[control_pool, pre_start:g].sum(axis=1)
                control_pool = control_pool[pre_cnt <= design.pre_max_above]
            else:
                control_pool = control_pool[:0]

        if design.control_below == "baseline":
            control_pool = control_pool[~above[control_pool, baseline_idx]]
        elif design.control_below == "baseline_event":
            control_pool = control_pool[(~above[control_pool, baseline_idx]) & (~above[control_pool, g])]
        elif design.control_below == "full_window":
            control_pool = control_pool[~above[control_pool, window_start : window_end + 1].any(axis=1)]
        elif design.control_below != "none":
            raise ValueError(f"Unknown control_below: {design.control_below}")

        if control_pool.size == 0:
            continue

        cutoffs = (g + k_vals).astype(np.int32, copy=False)
        t0_pool = t0_idx[control_pool].astype(np.int32, copy=False)
        eligible = (t0_pool[:, None] < 0) | (t0_pool[:, None] > cutoffs[None, :])

        # NDVI trajectories (levels, smoothed series used for event definition)
        ndvi_t = ndvi_s[treated_idx, window_start : window_end + 1]
        ndvi_c = ndvi_s[control_pool, window_start : window_end + 1]

        mt_ndvi, nt_ndvi = mean_with_mask(ndvi_t, np.ones_like(ndvi_t, dtype=bool))
        mc_ndvi, _ = mean_with_mask(ndvi_c, eligible)

        ok_ndvi = np.isfinite(mt_ndvi) & np.isfinite(mc_ndvi) & (nt_ndvi > 0)
        t_ndvi_num[ok_ndvi] += nt_ndvi[ok_ndvi] * mt_ndvi[ok_ndvi]
        t_ndvi_den[ok_ndvi] += nt_ndvi[ok_ndvi]
        c_ndvi_num[ok_ndvi] += nt_ndvi[ok_ndvi] * mc_ndvi[ok_ndvi]
        c_ndvi_den[ok_ndvi] += nt_ndvi[ok_ndvi]

        # LST trajectories (levels)
        lst_t = lst[treated_idx, window_start : window_end + 1]
        lst_c = lst[control_pool, window_start : window_end + 1]

        mt_lst, nt_lst = mean_with_mask(lst_t, np.ones_like(lst_t, dtype=bool))
        mc_lst, _ = mean_with_mask(lst_c, eligible)

        ok_lst = np.isfinite(mt_lst) & np.isfinite(mc_lst) & (nt_lst > 0)
        t_lst_num[ok_lst] += nt_lst[ok_lst] * mt_lst[ok_lst]
        t_lst_den[ok_lst] += nt_lst[ok_lst]
        c_lst_num[ok_lst] += nt_lst[ok_lst] * mc_lst[ok_lst]
        c_lst_den[ok_lst] += nt_lst[ok_lst]

        # LST deltas (baseline-normalized)
        base_t = baseline_vector(lst_t, baseline_pos, design.baseline_type, design.k_pre).astype(np.float32, copy=False)
        base_c = baseline_vector(lst_c, baseline_pos, design.baseline_type, design.k_pre).astype(np.float32, copy=False)
        dlst_t = lst_t - base_t[:, None]
        dlst_c = lst_c - base_c[:, None]

        mt_dlst, nt_dlst = mean_with_mask(dlst_t, np.ones_like(dlst_t, dtype=bool))
        mc_dlst, _ = mean_with_mask(dlst_c, eligible)

        ok_dlst = np.isfinite(mt_dlst) & np.isfinite(mc_dlst) & (nt_dlst > 0)
        t_dlst_num[ok_dlst] += nt_dlst[ok_dlst] * mt_dlst[ok_dlst]
        t_dlst_den[ok_dlst] += nt_dlst[ok_dlst]
        c_dlst_num[ok_dlst] += nt_dlst[ok_dlst] * mc_dlst[ok_dlst]
        c_dlst_den[ok_dlst] += nt_dlst[ok_dlst]

    def to_json_list(x: np.ndarray) -> list[float | None]:
        x = x.astype(np.float64, copy=False)
        return [float(v) if np.isfinite(v) else None for v in x]

    out = {
        "k": k_vals.astype(int).tolist(),
        "ndvi_treated_mean": to_json_list(np.where(t_ndvi_den > 0, t_ndvi_num / t_ndvi_den, np.nan)),
        "ndvi_controls_mean": to_json_list(np.where(c_ndvi_den > 0, c_ndvi_num / c_ndvi_den, np.nan)),
        "lst_treated_mean": to_json_list(np.where(t_lst_den > 0, t_lst_num / t_lst_den, np.nan)),
        "lst_controls_mean": to_json_list(np.where(c_lst_den > 0, c_lst_num / c_lst_den, np.nan)),
        "dlst_treated_mean": to_json_list(np.where(t_dlst_den > 0, t_dlst_num / t_dlst_den, np.nan)),
        "dlst_controls_mean": to_json_list(np.where(c_dlst_den > 0, c_dlst_num / c_dlst_den, np.nan)),
    }
    return out


def plot_pretrends(design: Phase5eDesign, traj: dict, out_path: Path) -> None:
    k = np.array(traj["k"], dtype=int)
    ndvi_t = np.array(traj["ndvi_treated_mean"], dtype=float)
    ndvi_c = np.array(traj["ndvi_controls_mean"], dtype=float)
    dlst_t = np.array(traj["dlst_treated_mean"], dtype=float)
    dlst_c = np.array(traj["dlst_controls_mean"], dtype=float)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    # Panel A: NDVI
    ax = axes[0]
    ax.plot(k, ndvi_t, label="Treated", color="#2E86AB", linewidth=2)
    ax.plot(k, ndvi_c, label="Controls (not-yet-treated)", color="#F18F01", linewidth=2)
    ax.axhline(design.ndvi_threshold, color="gray", linestyle="--", alpha=0.7, linewidth=1)
    ax.axvline(0, color="black", linestyle=":", alpha=0.7)
    ax.set_ylabel("Smoothed NDVI (levels)")
    ax.set_title("Phase 5e Credibility Check: Event-time NDVI and LST (treated vs controls)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, ncols=2)

    # Panel B: LST deltas
    ax = axes[1]
    ax.plot(k, dlst_t, label="Treated", color="#2E86AB", linewidth=2)
    ax.plot(k, dlst_c, label="Controls (not-yet-treated)", color="#F18F01", linewidth=2)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.7, linewidth=1)
    ax.axvline(0, color="black", linestyle=":", alpha=0.7)
    ax.set_xlabel("Event time k (months relative to first sustained greening)")
    ax.set_ylabel(f"Δ LST (°C) vs {('k=-1' if design.baseline_type=='k_-1' else 'mean pre')}")
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def compute_lulc_validation(
    treated_pixels: pd.DataFrame,
    seed: int,
    spotcheck_n: int,
    tag: str,
) -> tuple[dict, pd.DataFrame]:
    """
    Validation: compare treated pixels against LULC snapshots (2013/2017/2021/2024).

    For each treated pixel we define:
      - adoption_year from t0_time_idx
      - pre_year = latest snapshot year strictly < adoption_year
      - post_year = earliest snapshot year strictly > adoption_year
    """
    tp = treated_pixels.copy()
    tp["t0_year"] = ((tp["t0_time_idx"] - 1) // 12).astype(int)
    tp["t0_month"] = (((tp["t0_time_idx"] - 1) % 12) + 1).astype(int)

    def pre_year(y: int) -> int | None:
        c = [v for v in LULC_SNAPSHOT_YEARS if v < y]
        return max(c) if c else None

    def post_year(y: int) -> int | None:
        c = [v for v in LULC_SNAPSHOT_YEARS if v > y]
        return min(c) if c else None

    tp["lulc_pre_year"] = tp["t0_year"].map(pre_year)
    tp["lulc_post_year"] = tp["t0_year"].map(post_year)

    years_needed = sorted(set(tp["lulc_pre_year"].dropna().astype(int).tolist() + tp["lulc_post_year"].dropna().astype(int).tolist()))
    if not years_needed:
        raise RuntimeError("No LULC snapshot years identified for treated pixels.")

    con = duckdb.connect()
    con.register("treated", tp[["pixel_id"]])

    lulc_long = con.execute(
        f"""
        SELECT t.pixel_id, l.year, l.lulc
        FROM treated t
        JOIN read_parquet('{LULC_FILE}') l USING(pixel_id)
        WHERE l.year IN ({",".join([str(y) for y in years_needed])})
        """
    ).df()

    coords = con.execute(
        f"""
        SELECT t.pixel_id, c.lon, c.lat
        FROM treated t
        JOIN read_parquet('{COORDS_FILE}') c USING(pixel_id)
        """
    ).df()
    con.close()

    lulc_wide = (
        lulc_long.pivot_table(index="pixel_id", columns="year", values="lulc", aggfunc="first")
        .reset_index()
        .rename_axis(None, axis=1)
    )

    tp = tp.merge(lulc_wide, on="pixel_id", how="left", validate="one_to_one")
    tp = tp.merge(coords, on="pixel_id", how="left", validate="one_to_one")

    def row_lulc(row: pd.Series, year: int | None) -> int | float:
        if year is None:
            return np.nan
        return row.get(year, np.nan)

    tp["lulc_pre"] = tp.apply(lambda r: row_lulc(r, r["lulc_pre_year"]), axis=1)
    tp["lulc_post"] = tp.apply(lambda r: row_lulc(r, r["lulc_post_year"]), axis=1)

    valid = tp["lulc_pre"].notna() & tp["lulc_post"].notna()
    tp_valid = tp.loc[valid].copy()

    ct_pre = tp_valid["lulc_pre"].value_counts().sort_index()
    ct_post = tp_valid["lulc_post"].value_counts().sort_index()
    trans = pd.crosstab(tp_valid["lulc_pre"], tp_valid["lulc_post"]).reindex(index=[1, 2, 3, 4], columns=[1, 2, 3, 4], fill_value=0)

    switched_to_veg = int(((tp_valid["lulc_pre"] != 3) & (tp_valid["lulc_post"] == 3)).sum())
    stayed_veg = int(((tp_valid["lulc_pre"] == 3) & (tp_valid["lulc_post"] == 3)).sum())

    summary = {
        "tag": tag,
        "treated_pixels_total": int(tp.shape[0]),
        "treated_pixels_with_lulc_pre_post": int(tp_valid.shape[0]),
        "lulc_pre_year_dist": tp_valid["lulc_pre_year"].value_counts().sort_index().to_dict(),
        "lulc_post_year_dist": tp_valid["lulc_post_year"].value_counts().sort_index().to_dict(),
        "lulc_pre_counts": {LULC_LABELS.get(int(k), str(k)): int(v) for k, v in ct_pre.items()},
        "lulc_post_counts": {LULC_LABELS.get(int(k), str(k)): int(v) for k, v in ct_post.items()},
        "transition_counts": {
            LULC_LABELS.get(int(i), str(i)): {
                LULC_LABELS.get(int(j), str(j)): int(trans.loc[i, j]) for j in trans.columns
            }
            for i in trans.index
        },
        "switched_to_vegetation": switched_to_veg,
        "stayed_vegetation": stayed_veg,
        "switch_to_veg_share": float(switched_to_veg / tp_valid.shape[0]) if tp_valid.shape[0] else None,
        "post_veg_share": float((tp_valid["lulc_post"] == 3).mean()) if tp_valid.shape[0] else None,
    }

    # Spot-check sample
    rng = np.random.default_rng(seed)
    n = int(min(int(spotcheck_n), tp.shape[0]))
    sample_pix = rng.choice(tp["pixel_id"].to_numpy(), size=n, replace=False)
    spot = tp[tp["pixel_id"].isin(sample_pix)].copy()
    spot = spot.sort_values(["t0_time_idx", "pixel_id"])

    # Rename numeric snapshot columns for clean CSV
    rename_cols = {y: f"lulc_{y}" for y in LULC_SNAPSHOT_YEARS if y in spot.columns}
    spot = spot.rename(columns=rename_cols)
    for y in LULC_SNAPSHOT_YEARS:
        col = f"lulc_{y}"
        if col in spot.columns:
            spot[col] = spot[col].map(lambda v: LULC_LABELS.get(int(v), np.nan) if pd.notna(v) else np.nan)
    spot["lulc_pre"] = spot["lulc_pre"].map(lambda v: LULC_LABELS.get(int(v), np.nan) if pd.notna(v) else np.nan)
    spot["lulc_post"] = spot["lulc_post"].map(lambda v: LULC_LABELS.get(int(v), np.nan) if pd.notna(v) else np.nan)
    return summary, spot


def main() -> int:
    args = parse_args()
    tag = str(args.tag).strip()
    tag_suffix = f"_{tag}" if tag else ""

    if not PANEL_FILE.exists():
        raise SystemExit(f"Panel file not found: {PANEL_FILE}")

    design = load_phase5e_design(tag)
    cache_meta = find_riskset_cache_meta(
        cache_dir=Path(args.cache_dir),
        ndvi_threshold=design.ndvi_threshold,
        min_green_months=design.min_green_months,
        test_pixels=None,
    )
    pixel_ids, ndvi, lst = load_riskset_matrices(cache_meta)

    tt = load_treatment_times(tag)
    if tt.shape[0] != pixel_ids.size:
        raise RuntimeError("Treatment times do not match risk-set size; rerun Phase 5e with consistent caching.")

    # Verify alignment (expected: identical order)
    if not np.array_equal(tt["pixel_id"].to_numpy(dtype=np.int64, copy=False), pixel_ids):
        # Fallback: align by pixel_id
        tt = tt.set_index("pixel_id").loc[pixel_ids].reset_index()

    t0_time_idx = tt["t0_time_idx"].to_numpy(dtype=np.int64, copy=False)
    t0_idx = np.where(t0_time_idx >= 0, (t0_time_idx - START_TIME_IDX).astype(np.int32), -1).astype(np.int32, copy=False)

    # Support constraints for baseline window
    min_g = int(design.k_pre)
    max_g = int((T_MONTHS - 1) - design.k_post)
    supported = (t0_idx >= 0) & (t0_idx >= min_g) & (t0_idx <= max_g)

    cohorts_supported, cohorts_used = cohort_set_from_t0_idx(
        t0_idx=t0_idx,
        supported=supported,
        min_treated_per_cohort=int(args.min_treated_per_cohort),
    )
    if design.report_cohorts_used is not None and int(cohorts_used.size) != int(design.report_cohorts_used):
        print(
            f"[warn] cohorts_used={cohorts_used.size} but report has cohorts_used={design.report_cohorts_used}. "
            "If the Phase 5e run used a different --min-treated-per-cohort, rerun with the matching value."
        )

    used_treated_mask = supported & np.isin(t0_idx, cohorts_used)
    used_treated_idx = np.where(used_treated_mask)[0]

    # Smoothed NDVI for pre-trends and control definitions
    ndvi_s = compute_smoothed_ndvi(ndvi, design.smooth_type, design.smooth_window)

    traj = compute_event_time_trajectories(
        design=design,
        ndvi_s=ndvi_s,
        lst=lst,
        t0_idx=t0_idx,
        used_cohorts=cohorts_used,
    )

    fig_path = FIGS_DIR / f"phase5e_pretrends_ndvi_lst{tag_suffix}.png"
    plot_pretrends(design, traj, fig_path)

    # Summary diagnostics (pre-trend magnitudes)
    k = np.array(traj["k"], dtype=int)
    dlst_t = np.array([np.nan if v is None else v for v in traj["dlst_treated_mean"]], dtype=float)
    dlst_c = np.array([np.nan if v is None else v for v in traj["dlst_controls_mean"]], dtype=float)
    att = dlst_t - dlst_c

    lead_mask = (k <= -2) & (k >= -design.k_pre)
    pre_att = att[lead_mask]
    pre_max_abs = float(np.nanmax(np.abs(pre_att))) if np.isfinite(pre_att).any() else None

    ndvi_t = np.array([np.nan if v is None else v for v in traj["ndvi_treated_mean"]], dtype=float)
    ndvi_jump = None
    if np.any(k == 0) and np.any(k == -1):
        ndvi_jump = float(ndvi_t[k == 0][0] - ndvi_t[k == -1][0])

    summary = {
        "tag": tag,
        "design": {
            "ndvi_threshold": design.ndvi_threshold,
            "smooth_type": design.smooth_type,
            "smooth_window": design.smooth_window,
            "persistence_m": design.persistence_m,
            "pre_window": design.pre_window,
            "pre_max_above": design.pre_max_above,
            "k_pre": design.k_pre,
            "k_post": design.k_post,
            "baseline_type": design.baseline_type,
            "control_type": design.control_type,
            "control_below": design.control_below,
            "control_match_pre": design.control_match_pre,
            "controls_future_treated_only": design.controls_future_treated_only,
            "min_treated_per_cohort": int(args.min_treated_per_cohort),
        },
        "sample": {
            "ever_green_pixels": int(pixel_ids.size),
            "treated_supported": int(np.sum(supported)),
            "cohorts_supported": int(cohorts_supported.size),
            "cohorts_used": int(cohorts_used.size),
            "treated_used_cohorts": int(used_treated_idx.size),
        },
        "diagnostics": {
            "ndvi_jump_k0_minus_k_1": ndvi_jump,
            "pretrend_max_abs_att_leads_kneg": pre_max_abs,
        },
        "trajectories": traj,
        "artifacts": {
            "pretrends_figure": str(fig_path),
        },
    }

    summary_path = REPORT_DIR / f"phase5e_pretrends_validation_summary{tag_suffix}.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    # LULC validation + spot-check
    treated_tbl = pd.DataFrame(
        {
            "pixel_id": pixel_ids[used_treated_idx],
            "t0_time_idx": t0_time_idx[used_treated_idx],
        }
    )
    lulc_summary, spot = compute_lulc_validation(
        treated_pixels=treated_tbl,
        seed=int(args.seed),
        spotcheck_n=int(args.spotcheck_n),
        tag=tag,
    )

    lulc_summary_path = REPORT_DIR / f"phase5e_lulc_validation_summary{tag_suffix}.json"
    lulc_summary_path.write_text(json.dumps(lulc_summary, indent=2))

    spot_path = REPORT_DIR / f"phase5e_lulc_spotcheck{tag_suffix}.csv"
    spot.to_csv(spot_path, index=False)

    print(f"[ok] Pre-trends figure: {fig_path}")
    print(f"[ok] Summary JSON: {summary_path}")
    print(f"[ok] LULC summary JSON: {lulc_summary_path}")
    print(f"[ok] LULC spot-check CSV: {spot_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
