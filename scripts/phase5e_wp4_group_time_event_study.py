#!/usr/bin/env python3
"""WP4 group-time event study for alternative direct-LST estimands.

The estimator implements panel group-time ATTs:

    ATT(g, t) = E[Y_t - Y_{g-1} | G=g]
                - E_w[Y_t - Y_{g-1} | comparison units not treated by t].

Group-time effects are aggregated by treated-cohort size at each event month. Raw
LST is compared at identical calendar months within each group-time contrast, so
common calendar-time shocks cancel without using a full-panel climatology that is
contaminated by treated post-adoption outcomes.

The treatment-time parquet is generated separately by
phase5e_event_study_extensive.py. The ``first_entry`` estimand uses the first
qualifying threshold entry without persistence selection. The
``sustained_onset`` estimand dates the onset of a retrospectively confirmed
persistent run and is descriptive because future persistence determines sample
membership at onset. The ``sustained_confirmation`` estimand dates the final
month of the first confirmed 12-month run and describes incremental changes
after establishment rather than effects at onset. Both trailing and centered
smoothing can be audited.

Inference includes original-pixel clustering, 1 km and 2 km spatial blocks,
adoption-month (cohort) heterogeneity, multiplier-bootstrap simultaneous bands,
joint lead tests, cohort estimates, leave-one-cohort-out paths, and pre-event
placebo dates. CEM is available as a prominent, pre-treatment-only reweighting
variant.
"""

from __future__ import annotations

import argparse
import csv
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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pyproj import Transformer
from scipy.stats import chi2, norm

from phase5e_event_study_extensive import (
    centered_mean,
    cem_reweight_controls,
    compute_match_features,
    trailing_mean,
)
from revision_paths import REPO_DIR, REVISION_REPORT_DIR


DATA_DIR = REPO_DIR / "data" / "analysis"
COORDS_FILE = DATA_DIR / "coordinates.parquet"
REPORT_DIR = REPO_DIR / "reports"
FIGS_DIR = REPORT_DIR / "Figs"
CACHE_DIR_DEFAULT = REPORT_DIR / "cache" / "phase5e"

START_YEAR = 2013
START_MONTH = 4
END_YEAR = 2024
END_MONTH = 12
START_TIME_IDX = START_YEAR * 12 + START_MONTH
END_TIME_IDX = END_YEAR * 12 + END_MONTH
T_MONTHS = END_TIME_IDX - START_TIME_IDX + 1


@dataclass(frozen=True)
class Params:
    tag: str
    treatment_times_tag: str
    estimand: str
    ndvi_threshold: float
    min_green_months: int
    smooth_type: str
    smooth_window: int
    pre_window: int
    pre_max_above: int
    k_pre: int
    k_post: int
    min_treated_per_cohort: int
    controls_future_treated_only: bool
    control_below: str
    control_match_pre: bool
    control_weighting: str
    cem_bins: int
    cem_features: tuple[str, ...]
    match_min_pre_obs: int
    max_controls_per_cohort: int | None
    tile_meters: tuple[int, ...]
    bootstrap_reps: int
    placebo_shifts: tuple[int, ...]
    seed: int
    cache_dir: str
    max_cohorts: int | None


@dataclass
class CohortDesign:
    cohort_t0: int
    treated_idx: np.ndarray
    control_idx: np.ndarray
    control_weights: np.ndarray
    treated_raw: int
    controls_initial: int
    controls_after_preperiod: int
    controls_after_state_filter: int
    immediate_persistent_12: int
    match_stats: dict | None
    covariate_balance: dict


def parse_args() -> Params:
    parser = argparse.ArgumentParser(
        description="WP4 group-time event study for first-entry and sustained-onset estimands"
    )
    parser.add_argument("--tag", default="wp4_gt_unweighted")
    parser.add_argument("--treatment-times-tag", default="wp3_timing_trailing_entry")
    parser.add_argument(
        "--estimand",
        choices=["first_entry", "sustained_onset", "sustained_confirmation"],
        default="first_entry",
    )
    parser.add_argument("--ndvi-threshold", type=float, default=0.2)
    parser.add_argument("--min-green-months", type=int, default=3)
    parser.add_argument(
        "--smooth-type",
        choices=["trailing_mean", "centered_mean"],
        default="trailing_mean",
    )
    parser.add_argument("--smooth-window", type=int, default=3)
    parser.add_argument("--pre-window", type=int, default=12)
    parser.add_argument("--pre-max-above", type=int, default=0)
    parser.add_argument("--k-pre", type=int, default=12)
    parser.add_argument("--k-post", type=int, default=24)
    parser.add_argument("--min-treated-per-cohort", type=int, default=200)
    parser.add_argument("--controls-include-never-treated", action="store_true")
    parser.add_argument(
        "--control-below",
        choices=["none", "baseline", "baseline_event", "full_window"],
        default="baseline_event",
    )
    parser.add_argument("--no-control-match-pre", action="store_true")
    parser.add_argument("--control-weighting", choices=["none", "cem"], default="none")
    parser.add_argument("--cem-bins", type=int, default=3)
    parser.add_argument(
        "--cem-features",
        default="lst_slope,lst_amp,ndvi_mean,ndvi_slope",
    )
    parser.add_argument("--match-min-pre-obs", type=int, default=10)
    parser.add_argument(
        "--max-controls-per-cohort",
        type=int,
        default=0,
        help="Zero keeps all eligible controls; positive values sample before CEM.",
    )
    parser.add_argument("--tile-meters", default="1000,2000")
    parser.add_argument("--bootstrap-reps", type=int, default=999)
    parser.add_argument("--placebo-shifts", default="6,12")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--cache-dir", default=str(CACHE_DIR_DEFAULT))
    parser.add_argument(
        "--max-cohorts",
        type=int,
        default=0,
        help="Testing only: retain the first N eligible cohorts; zero uses all.",
    )
    args = parser.parse_args()

    if args.smooth_window < 1:
        raise SystemExit("--smooth-window must be at least 1")
    if args.smooth_type == "centered_mean" and args.smooth_window % 2 == 0:
        raise SystemExit("--smooth-window must be odd for centered smoothing")
    if args.pre_window < 1:
        raise SystemExit("WP4 requires a positive pre-window")
    if args.k_pre < 2 or args.k_post < 1:
        raise SystemExit("--k-pre must be >=2 and --k-post >=1")
    if args.bootstrap_reps < 99:
        raise SystemExit("--bootstrap-reps must be at least 99")

    features = tuple(x.strip() for x in args.cem_features.split(",") if x.strip())
    allowed = {"lst_slope", "lst_amp", "ndvi_mean", "ndvi_slope"}
    if set(features) - allowed:
        raise SystemExit(f"Unsupported CEM features: {sorted(set(features) - allowed)}")
    tiles = tuple(sorted({int(x) for x in args.tile_meters.split(",") if x.strip()}))
    if not tiles or min(tiles) <= 0:
        raise SystemExit("--tile-meters must contain positive integers")
    shifts = tuple(sorted({int(x) for x in args.placebo_shifts.split(",") if x.strip()}))
    if not shifts or min(shifts) < 2:
        raise SystemExit("--placebo-shifts must contain integers >=2")

    return Params(
        tag=str(args.tag).strip(),
        treatment_times_tag=str(args.treatment_times_tag).strip(),
        estimand=str(args.estimand),
        ndvi_threshold=float(args.ndvi_threshold),
        min_green_months=int(args.min_green_months),
        smooth_type=str(args.smooth_type),
        smooth_window=int(args.smooth_window),
        pre_window=int(args.pre_window),
        pre_max_above=int(args.pre_max_above),
        k_pre=int(args.k_pre),
        k_post=int(args.k_post),
        min_treated_per_cohort=int(args.min_treated_per_cohort),
        controls_future_treated_only=not bool(args.controls_include_never_treated),
        control_below=str(args.control_below),
        control_match_pre=not bool(args.no_control_match_pre),
        control_weighting=str(args.control_weighting),
        cem_bins=int(args.cem_bins),
        cem_features=features,
        match_min_pre_obs=int(args.match_min_pre_obs),
        max_controls_per_cohort=(
            int(args.max_controls_per_cohort) if int(args.max_controls_per_cohort) > 0 else None
        ),
        tile_meters=tiles,
        bootstrap_reps=int(args.bootstrap_reps),
        placebo_shifts=shifts,
        seed=int(args.seed),
        cache_dir=str(args.cache_dir),
        max_cohorts=int(args.max_cohorts) if int(args.max_cohorts) > 0 else None,
    )


def find_riskset_cache_meta(cache_dir: Path, threshold: float, min_months: int) -> dict:
    for path in sorted(cache_dir.glob("riskset_*.json")):
        meta = json.loads(path.read_text())
        risk = meta.get("risk_set", {})
        if (
            float(risk.get("ndvi_threshold")) == float(threshold)
            and int(risk.get("min_green_months")) == int(min_months)
            and risk.get("test_pixels") is None
        ):
            return meta
    raise FileNotFoundError(
        f"No risk-set cache for threshold={threshold}, min_green_months={min_months}"
    )


def load_riskset(meta: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    artifacts = meta["artifacts"]
    pixel_ids = np.load(artifacts["pixel_ids_path"], mmap_mode="r")
    ndvi = np.load(artifacts["ndvi_path"], mmap_mode="r")
    lst = np.load(artifacts["lst_path"], mmap_mode="r")
    if ndvi.shape != (pixel_ids.size, T_MONTHS) or lst.shape != ndvi.shape:
        raise RuntimeError("Risk-set cache matrices have unexpected dimensions")
    return pixel_ids.astype(np.int64, copy=False), ndvi, lst


def load_treatment_times(tag: str, pixel_ids: np.ndarray) -> np.ndarray:
    path = REPORT_DIR / f"phase5e_treatment_times_extensive_{tag}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Treatment-time file not found: {path}")
    table = pq.read_table(path, columns=["pixel_id", "t0_time_idx"])
    pid = table["pixel_id"].to_numpy().astype(np.int64, copy=False)
    t0_abs = table["t0_time_idx"].to_numpy().astype(np.int64, copy=False)
    if not np.array_equal(pid, pixel_ids):
        order = np.argsort(pid)
        pos = np.searchsorted(pid[order], pixel_ids)
        if not np.array_equal(pid[order][pos], pixel_ids):
            raise RuntimeError("Treatment-time pixels do not match the risk-set cache")
        t0_abs = t0_abs[order][pos]
    return np.where(t0_abs >= 0, t0_abs - START_TIME_IDX, -1).astype(np.int32)


def load_risk_coordinates(pixel_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    table = pq.read_table(COORDS_FILE, columns=["lon", "lat"])
    lon_all = table["lon"].to_numpy().astype(np.float64, copy=False)
    lat_all = table["lat"].to_numpy().astype(np.float64, copy=False)
    if int(pixel_ids.max()) >= len(lon_all):
        raise RuntimeError("Coordinate table does not cover all risk-set pixel IDs")
    lon = lon_all[pixel_ids].copy()
    lat = lat_all[pixel_ids].copy()
    del table, lon_all, lat_all
    return lon, lat


def build_tile_codes(lon: np.ndarray, lat: np.ndarray, tile_meters: int) -> np.ndarray:
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32640", always_xy=True)
    east, north = transformer.transform(lon, lat)
    tile_x = np.floor_divide(np.asarray(east, dtype=np.int64), tile_meters)
    tile_y = np.floor_divide(np.asarray(north, dtype=np.int64), tile_meters)
    _, code = np.unique(
        np.stack([tile_x, tile_y], axis=1), axis=0, return_inverse=True
    )
    return code.astype(np.int32, copy=False)


def time_label(relative_t: int) -> str:
    absolute = START_TIME_IDX + int(relative_t)
    year = (absolute - 1) // 12
    month = ((absolute - 1) % 12) + 1
    return f"{year:04d}-{month:02d}"


def supported_cohorts(t0_idx: np.ndarray, params: Params) -> np.ndarray:
    supported = (
        (t0_idx >= params.k_pre)
        & (t0_idx <= (T_MONTHS - 1 - params.k_post))
    )
    cohorts, counts = np.unique(t0_idx[supported], return_counts=True)
    keep = (cohorts >= 0) & (counts >= params.min_treated_per_cohort)
    selected = cohorts[keep].astype(np.int32)
    if params.max_cohorts is not None:
        selected = selected[: params.max_cohorts]
    return selected


def select_controls(
    anchor: int,
    treated_cohort: int,
    t0_idx: np.ndarray,
    above: np.ndarray,
    params: Params,
) -> tuple[np.ndarray, dict]:
    baseline = anchor - 1
    if params.controls_future_treated_only:
        mask = (t0_idx > baseline) & (t0_idx != treated_cohort)
    elif params.estimand == "sustained_onset":
        mask = ((t0_idx < 0) | (t0_idx > baseline)) & (t0_idx != treated_cohort)
    controls = np.where(mask)[0]
    counts = {"initial": int(controls.size)}

    if params.control_match_pre:
        pre_start = anchor - params.pre_window
        if pre_start < 0:
            controls = controls[:0]
        else:
            pre_count = above[controls, pre_start:anchor].sum(axis=1)
            controls = controls[pre_count <= params.pre_max_above]
    counts["after_preperiod"] = int(controls.size)

    window_start = max(0, anchor - params.k_pre)
    window_end = min(T_MONTHS - 1, anchor + params.k_post)
    if params.control_below == "baseline":
        controls = controls[~above[controls, baseline]]
    elif params.control_below == "baseline_event":
        controls = controls[(~above[controls, baseline]) & (~above[controls, anchor])]
    elif params.control_below == "full_window":
        controls = controls[~above[controls, window_start : window_end + 1].any(axis=1)]
    counts["after_state_filter"] = int(controls.size)
    return controls.astype(np.int32, copy=False), counts


def build_designs(
    cohorts: np.ndarray,
    t0_idx: np.ndarray,
    above: np.ndarray,
    ndvi: np.ndarray,
    lst: np.ndarray,
    params: Params,
    rng: np.random.Generator,
) -> list[CohortDesign]:
    designs: list[CohortDesign] = []
    for position, g_value in enumerate(cohorts, start=1):
        g = int(g_value)
        treated = np.where(t0_idx == g)[0].astype(np.int32, copy=False)
        treated_raw = int(treated.size)
        controls, counts = select_controls(g, g, t0_idx, above, params)
        if params.max_controls_per_cohort and controls.size > params.max_controls_per_cohort:
            controls = rng.choice(
                controls, size=params.max_controls_per_cohort, replace=False
            ).astype(np.int32, copy=False)

        match_stats = None
        if params.control_weighting == "cem":
            treated, controls, weights, match_stats = cem_reweight_controls(
                treated_idx=treated,
                control_idx=controls,
                lst=lst,
                ndvi=ndvi,
                pre_start=g - params.pre_window,
                pre_end=g - 1,
                features=params.cem_features,
                bins=params.cem_bins,
                min_pre_obs=params.match_min_pre_obs,
            )
        else:
            weights = np.ones(controls.size, dtype=np.float64)

        if treated.size < params.min_treated_per_cohort or controls.size == 0:
            continue
        balance = covariate_balance(
            treated,
            controls,
            weights,
            lst,
            ndvi,
            g - params.pre_window,
            g - 1,
            params.cem_features,
        )
        immediate_persistent = int(above[treated, g : g + 12].all(axis=1).sum())
        designs.append(
            CohortDesign(
                cohort_t0=g,
                treated_idx=treated.astype(np.int32, copy=False),
                control_idx=controls.astype(np.int32, copy=False),
                control_weights=weights.astype(np.float64, copy=False),
                treated_raw=treated_raw,
                controls_initial=counts["initial"],
                controls_after_preperiod=counts["after_preperiod"],
                controls_after_state_filter=counts["after_state_filter"],
                immediate_persistent_12=immediate_persistent,
                match_stats=match_stats,
                covariate_balance=balance,
            )
        )
        if position % 15 == 0 or position == len(cohorts):
            print(f"  Built cohort designs: {position}/{len(cohorts)}", flush=True)
    return designs


def covariate_balance(
    treated_idx: np.ndarray,
    control_idx: np.ndarray,
    control_weights: np.ndarray,
    lst: np.ndarray,
    ndvi: np.ndarray,
    pre_start: int,
    pre_end: int,
    features: tuple[str, ...],
) -> dict:
    treated_features = compute_match_features(
        lst, ndvi, treated_idx, pre_start, pre_end
    )
    control_features = compute_match_features(
        lst, ndvi, control_idx, pre_start, pre_end
    )
    output: dict[str, dict] = {}
    for feature in features:
        treated = treated_features[feature]
        control = control_features[feature]
        valid_t = np.isfinite(treated)
        valid_c = np.isfinite(control) & np.isfinite(control_weights) & (control_weights > 0)
        if valid_t.sum() < 2 or valid_c.sum() < 2:
            output[feature] = {
                "treated_mean": None,
                "control_mean": None,
                "standardized_mean_difference": None,
            }
            continue
        weights = control_weights[valid_c]
        weights = weights / np.sum(weights)
        treated_mean = float(np.mean(treated[valid_t]))
        control_mean = float(np.sum(weights * control[valid_c]))
        treated_variance = float(np.var(treated[valid_t], ddof=1))
        control_variance = float(
            np.sum(weights * (control[valid_c] - control_mean) ** 2)
        )
        scale = math.sqrt(max((treated_variance + control_variance) / 2.0, 0.0))
        smd = (treated_mean - control_mean) / scale if scale > 0 else math.nan
        output[feature] = {
            "treated_mean": treated_mean,
            "control_mean": control_mean,
            "standardized_mean_difference": float(smd) if np.isfinite(smd) else None,
        }
    return output


def summarize_balance(designs: list[CohortDesign], features: tuple[str, ...]) -> dict:
    output: dict[str, dict] = {}
    all_values: list[float] = []
    for feature in features:
        values = [
            abs(float(d.covariate_balance[feature]["standardized_mean_difference"]))
            for d in designs
            if d.covariate_balance[feature]["standardized_mean_difference"] is not None
        ]
        all_values.extend(values)
        output[feature] = {
            "cohorts": len(values),
            "mean_absolute_smd": float(np.mean(values)) if values else None,
            "median_absolute_smd": float(np.median(values)) if values else None,
            "max_absolute_smd": float(np.max(values)) if values else None,
        }
    output["overall"] = {
        "mean_absolute_smd": float(np.mean(all_values)) if all_values else None,
        "median_absolute_smd": float(np.median(all_values)) if all_values else None,
        "max_absolute_smd": float(np.max(all_values)) if all_values else None,
    }
    return output


def safe_weighted_mean(values: np.ndarray, weights: np.ndarray) -> tuple[float, float, int]:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        return math.nan, 0.0, 0
    w = weights[valid]
    value = float(np.sum(w * values[valid], dtype=np.float64) / np.sum(w))
    effective_n = float(np.sum(w) ** 2 / np.sum(w * w))
    return value, effective_n, int(valid.sum())


def estimate_group_time(
    designs: list[CohortDesign],
    t0_idx: np.ndarray,
    lst: np.ndarray,
    k_values: np.ndarray,
) -> dict[str, np.ndarray]:
    groups = len(designs)
    count_k = len(k_values)
    att = np.full((groups, count_k), np.nan, dtype=np.float64)
    mean_t = np.full_like(att, np.nan)
    mean_c = np.full_like(att, np.nan)
    n_t = np.zeros((groups, count_k), dtype=np.int32)
    n_c = np.zeros((groups, count_k), dtype=np.int32)
    eff_c = np.zeros((groups, count_k), dtype=np.float64)

    for row, design in enumerate(designs):
        g = design.cohort_t0
        baseline_t = lst[design.treated_idx, g - 1].astype(np.float64, copy=False)
        baseline_c = lst[design.control_idx, g - 1].astype(np.float64, copy=False)
        t0_c = t0_idx[design.control_idx]
        for col, k_value in enumerate(k_values):
            calendar_t = g + int(k_value)
            diff_t = (
                lst[design.treated_idx, calendar_t].astype(np.float64, copy=False)
                - baseline_t
            )
            valid_t = np.isfinite(diff_t)
            if valid_t.any():
                mean_t[row, col] = float(np.mean(diff_t[valid_t]))
                n_t[row, col] = int(valid_t.sum())

            diff_c = (
                lst[design.control_idx, calendar_t].astype(np.float64, copy=False)
                - baseline_c
            )
            eligible = (t0_c < 0) | (t0_c > calendar_t)
            weighted = np.where(eligible, design.control_weights, 0.0)
            control_mean, effective_n, valid_n = safe_weighted_mean(diff_c, weighted)
            mean_c[row, col] = control_mean
            eff_c[row, col] = effective_n
            n_c[row, col] = valid_n
            if np.isfinite(mean_t[row, col]) and np.isfinite(control_mean):
                att[row, col] = mean_t[row, col] - control_mean

    return {
        "att": att,
        "mean_treated_change": mean_t,
        "mean_control_change": mean_c,
        "treated_observations": n_t,
        "control_observations": n_c,
        "control_effective_n": eff_c,
    }


def aggregate_group_time(
    designs: list[CohortDesign], att: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    cohort_weight = np.array([d.treated_idx.size for d in designs], dtype=np.float64)
    valid = np.isfinite(att)
    raw_weight = valid * cohort_weight[:, None]
    denom = raw_weight.sum(axis=0)
    aggregation_weight = np.divide(
        raw_weight,
        denom[None, :],
        out=np.zeros_like(raw_weight),
        where=denom[None, :] > 0,
    )
    beta = np.sum(np.where(valid, att, 0.0) * aggregation_weight, axis=0)
    beta[denom == 0] = np.nan
    return beta, aggregation_weight


def influence_scores(
    designs: list[CohortDesign],
    t0_idx: np.ndarray,
    lst: np.ndarray,
    k_values: np.ndarray,
    group_time: dict[str, np.ndarray],
    aggregation_weight: np.ndarray,
    n_pixels: int,
) -> np.ndarray:
    scores = np.zeros((n_pixels, len(k_values)), dtype=np.float32)
    mean_t = group_time["mean_treated_change"]
    mean_c = group_time["mean_control_change"]

    for row, design in enumerate(designs):
        g = design.cohort_t0
        baseline_t = lst[design.treated_idx, g - 1].astype(np.float64, copy=False)
        baseline_c = lst[design.control_idx, g - 1].astype(np.float64, copy=False)
        t0_c = t0_idx[design.control_idx]
        for col, k_value in enumerate(k_values):
            a = float(aggregation_weight[row, col])
            if a == 0 or not np.isfinite(mean_t[row, col]) or not np.isfinite(mean_c[row, col]):
                continue
            calendar_t = g + int(k_value)

            diff_t = (
                lst[design.treated_idx, calendar_t].astype(np.float64, copy=False)
                - baseline_t
            )
            valid_t = np.isfinite(diff_t)
            if valid_t.any():
                ids = design.treated_idx[valid_t]
                contribution = a * (diff_t[valid_t] - mean_t[row, col]) / valid_t.sum()
                scores[ids, col] += contribution.astype(np.float32, copy=False)

            diff_c = (
                lst[design.control_idx, calendar_t].astype(np.float64, copy=False)
                - baseline_c
            )
            eligible = (t0_c < 0) | (t0_c > calendar_t)
            valid_c = eligible & np.isfinite(diff_c) & (design.control_weights > 0)
            if valid_c.any():
                w = design.control_weights[valid_c]
                ids = design.control_idx[valid_c]
                contribution = (
                    -a
                    * (w / np.sum(w))
                    * (diff_c[valid_c] - mean_c[row, col])
                )
                scores[ids, col] += contribution.astype(np.float32, copy=False)
    return scores


def collapse_scores(scores: np.ndarray, cluster_code: np.ndarray) -> np.ndarray:
    groups = int(cluster_code.max()) + 1
    collapsed = np.empty((groups, scores.shape[1]), dtype=np.float64)
    for col in range(scores.shape[1]):
        collapsed[:, col] = np.bincount(
            cluster_code,
            weights=scores[:, col].astype(np.float64, copy=False),
            minlength=groups,
        )
    return collapsed


def covariance_from_scores(cluster_scores: np.ndarray) -> np.ndarray:
    groups = cluster_scores.shape[0]
    covariance = cluster_scores.T @ cluster_scores
    if groups > 1:
        covariance *= groups / (groups - 1.0)
    return covariance


def cohort_heterogeneity_scores(
    att: np.ndarray, beta: np.ndarray, aggregation_weight: np.ndarray
) -> np.ndarray:
    centered = np.where(np.isfinite(att), att - beta[None, :], 0.0)
    return aggregation_weight * centered


def standard_errors(covariance: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(np.diag(covariance), 0.0))


def wald_test(beta: np.ndarray, covariance: np.ndarray, indices: np.ndarray) -> dict:
    b = beta[indices]
    v = covariance[np.ix_(indices, indices)]
    finite = np.isfinite(b) & np.isfinite(np.diag(v))
    b = b[finite]
    v = v[np.ix_(finite, finite)]
    if b.size == 0:
        return {"statistic": None, "df": 0, "p_value": None}
    rank = int(np.linalg.matrix_rank(v))
    if rank == 0:
        return {"statistic": None, "df": 0, "p_value": None}
    statistic = float(b @ np.linalg.pinv(v) @ b)
    return {
        "statistic": statistic,
        "df": rank,
        "p_value": float(chi2.sf(statistic, rank)),
    }


def linear_contrast(
    beta: np.ndarray, covariance: np.ndarray, indices: np.ndarray
) -> dict:
    weights = np.zeros(len(beta), dtype=np.float64)
    weights[indices] = 1.0 / len(indices)
    estimate = float(weights @ beta)
    variance = float(weights @ covariance @ weights)
    se = math.sqrt(max(variance, 0.0))
    z = estimate / se if se > 0 else math.nan
    return {
        "estimate": estimate,
        "se": se,
        "ci95": [estimate - 1.96 * se, estimate + 1.96 * se],
        "z": z,
        "p_value": float(2.0 * norm.sf(abs(z))) if np.isfinite(z) else None,
    }


def multiplier_critical_value(
    cluster_scores: np.ndarray,
    se: np.ndarray,
    reps: int,
    seed: int,
) -> float:
    valid = np.isfinite(se) & (se > 0)
    rng = np.random.default_rng(seed)
    maxima: list[np.ndarray] = []
    chunk = 100
    for start in range(0, reps, chunk):
        count = min(chunk, reps - start)
        multiplier = rng.choice(
            np.array([-1.0, 1.0]), size=(count, cluster_scores.shape[0])
        )
        draw = multiplier @ cluster_scores
        maxima.append(np.max(np.abs(draw[:, valid] / se[valid][None, :]), axis=1))
    return float(np.quantile(np.concatenate(maxima), 0.95))


def leave_one_cohort_out(
    designs: list[CohortDesign], att: np.ndarray
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    cohort_weight = np.array([d.treated_idx.size for d in designs], dtype=np.float64)
    paths = np.full((len(designs), att.shape[1]), np.nan, dtype=np.float64)
    rows: list[dict] = []
    for omitted in range(len(designs)):
        valid = np.isfinite(att)
        valid[omitted, :] = False
        weight = valid * cohort_weight[:, None]
        denom = weight.sum(axis=0)
        paths[omitted] = np.divide(
            np.sum(np.where(valid, att, 0.0) * weight, axis=0),
            denom,
            out=np.full(att.shape[1], np.nan),
            where=denom > 0,
        )
        rows.append(
            {
                "omitted_cohort_t0": designs[omitted].cohort_t0,
                "omitted_cohort": time_label(designs[omitted].cohort_t0),
            }
        )
    return rows, np.nanmin(paths, axis=0), np.nanmax(paths, axis=0)


def estimate_placebo(
    shift: int,
    cohorts: np.ndarray,
    t0_idx: np.ndarray,
    above: np.ndarray,
    ndvi: np.ndarray,
    lst: np.ndarray,
    params: Params,
    rng: np.random.Generator,
) -> dict:
    placebo_k = np.arange(0, shift, dtype=np.int32)
    group_rows: list[np.ndarray] = []
    weights: list[float] = []
    cohort_labels: list[int] = []

    for g_value in cohorts:
        g = int(g_value)
        anchor = g - shift
        if anchor - params.pre_window < 0 or anchor + shift - 1 >= g:
            continue
        treated = np.where(t0_idx == g)[0].astype(np.int32, copy=False)
        controls, _ = select_controls(anchor, g, t0_idx, above, params)
        if params.max_controls_per_cohort and controls.size > params.max_controls_per_cohort:
            controls = rng.choice(
                controls, size=params.max_controls_per_cohort, replace=False
            ).astype(np.int32, copy=False)
        if params.control_weighting == "cem":
            treated, controls, control_weights, _ = cem_reweight_controls(
                treated_idx=treated,
                control_idx=controls,
                lst=lst,
                ndvi=ndvi,
                pre_start=anchor - params.pre_window,
                pre_end=anchor - 1,
                features=params.cem_features,
                bins=params.cem_bins,
                min_pre_obs=params.match_min_pre_obs,
            )
        else:
            control_weights = np.ones(controls.size, dtype=np.float64)
        if treated.size < params.min_treated_per_cohort or controls.size == 0:
            continue

        baseline_t = lst[treated, anchor - 1].astype(np.float64, copy=False)
        baseline_c = lst[controls, anchor - 1].astype(np.float64, copy=False)
        t0_c = t0_idx[controls]
        effects = np.full(len(placebo_k), np.nan, dtype=np.float64)
        for col, k_value in enumerate(placebo_k):
            calendar_t = anchor + int(k_value)
            diff_t = lst[treated, calendar_t].astype(np.float64, copy=False) - baseline_t
            valid_t = np.isfinite(diff_t)
            diff_c = lst[controls, calendar_t].astype(np.float64, copy=False) - baseline_c
            eligible = (t0_c < 0) | (t0_c > calendar_t)
            mean_control, _, _ = safe_weighted_mean(
                diff_c, np.where(eligible, control_weights, 0.0)
            )
            if valid_t.any() and np.isfinite(mean_control):
                effects[col] = float(np.mean(diff_t[valid_t]) - mean_control)
        if np.isfinite(effects).any():
            group_rows.append(effects)
            weights.append(float(treated.size))
            cohort_labels.append(g)

    if not group_rows:
        return {"shift_months": shift, "error": "No placebo cohorts were estimable"}
    group_att = np.vstack(group_rows)
    weight = np.asarray(weights, dtype=np.float64)
    valid = np.isfinite(group_att)
    raw = valid * weight[:, None]
    denom = raw.sum(axis=0)
    agg_weight = np.divide(raw, denom[None, :], out=np.zeros_like(raw), where=denom[None, :] > 0)
    beta = np.sum(np.where(valid, group_att, 0.0) * agg_weight, axis=0)
    cohort_scores = agg_weight * np.where(valid, group_att - beta[None, :], 0.0)
    covariance = covariance_from_scores(cohort_scores)
    indices = np.arange(len(placebo_k), dtype=int)
    return {
        "shift_months": shift,
        "event_times": placebo_k.tolist(),
        "cohorts": len(group_rows),
        "cohort_t0": cohort_labels,
        "beta": beta.tolist(),
        "se_adoption_month": standard_errors(covariance).tolist(),
        "joint_test": wald_test(beta, covariance, indices),
        "average_pseudo_post": linear_contrast(beta, covariance, indices),
    }


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(
    k_values: np.ndarray,
    beta: np.ndarray,
    se_primary: np.ndarray,
    simultaneous_halfwidth: np.ndarray,
    loco_min: np.ndarray,
    loco_max: np.ndarray,
    out_path: Path,
    title: str,
    event_axis_label: str,
) -> None:
    figure, axis = plt.subplots(figsize=(10.5, 5.8))
    axis.fill_between(
        k_values,
        beta - simultaneous_halfwidth,
        beta + simultaneous_halfwidth,
        color="#9ecae1",
        alpha=0.38,
        label="95% simultaneous envelope",
    )
    axis.fill_between(
        k_values,
        loco_min,
        loco_max,
        color="#fdae6b",
        alpha=0.25,
        label="Leave-one-cohort-out range",
    )
    axis.errorbar(
        k_values,
        beta,
        yerr=1.96 * se_primary,
        fmt="o-",
        markersize=3.5,
        linewidth=1.5,
        capsize=2.5,
        color="#08519c",
        label="Group-time ATT (pointwise 95% CI)",
    )
    axis.axhline(0, color="black", linewidth=0.8, linestyle="--")
    axis.axvline(0, color="black", linewidth=0.8, linestyle=":")
    axis.set_xlabel(event_axis_label)
    axis.set_ylabel("Raw-LST change relative to k=-1 (°C)")
    axis.set_title(title)
    axis.grid(alpha=0.2)
    axis.legend(frameon=False, fontsize=8, ncol=2)
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    params = parse_args()
    start = time.time()
    if params.estimand == "first_entry":
        estimand_label = "Initial NDVI-state entry"
        treatment_definition = (
            f"first {params.smooth_type.replace('_', ' ')} {params.smooth_window}-month "
            f"NDVI entry above {params.ndvi_threshold:g} after a {params.pre_window}-month clean pre-period"
        )
        persistence_used = False
        persistence_interpretation = (
            "Descriptive post-entry outcome only; it is not used to select or date treatment."
        )
        event_axis_label = "Event month relative to initial NDVI-state entry"
    elif params.estimand == "sustained_onset":
        estimand_label = "Retrospectively confirmed sustained-run onset"
        treatment_definition = (
            f"onset of the first retrospectively confirmed 12-month run above {params.ndvi_threshold:g} "
            f"using a {params.smooth_type.replace('_', ' ')} {params.smooth_window}-month NDVI series "
            f"after a {params.pre_window}-month clean pre-period"
        )
        persistence_used = True
        persistence_interpretation = (
            "Twelve-month persistence defines the sustained-greening estimand. Because the run is dated at "
            "onset, sample membership is determined retrospectively using the following 11 months; estimates "
            "are interpreted as descriptive successful-establishment contrasts."
        )
        event_axis_label = "Event month relative to retrospectively confirmed sustained-run onset"
    else:
        estimand_label = "Confirmed sustained establishment"
        treatment_definition = (
            f"final month of the first confirmed 12-month run above {params.ndvi_threshold:g} "
            f"using a {params.smooth_type.replace('_', ' ')} {params.smooth_window}-month NDVI series"
        )
        persistence_used = True
        persistence_interpretation = (
            "The event is dated only when the 12-month run has been observed. No information after "
            "confirmation establishes the date. Because exposure began 11 months earlier, this analysis "
            "describes incremental changes around confirmed establishment and is not an onset-effect design."
        )
        event_axis_label = "Event month relative to confirmed sustained establishment"
    uses_future_smoothing = params.smooth_type == "centered_mean" and params.smooth_window > 1
    uses_future_information = uses_future_smoothing or params.estimand == "sustained_onset"

    print(f"[direct-temperature] {estimand_label} group-time LST analysis")
    print("=" * 76)
    for key, value in asdict(params).items():
        print(f"  - {key}: {value}")

    meta = find_riskset_cache_meta(
        Path(params.cache_dir), params.ndvi_threshold, params.min_green_months
    )
    pixel_ids, ndvi, lst = load_riskset(meta)
    t0_idx = load_treatment_times(params.treatment_times_tag, pixel_ids)
    print(f"Risk-set pixels: {pixel_ids.size:,}")
    print(f"Timed treated pixels: {int((t0_idx >= 0).sum()):,}")

    print(f"Computing {params.smooth_type.replace('_', ' ')} NDVI state...", flush=True)
    if params.smooth_type == "trailing_mean":
        ndvi_smoothed = trailing_mean(ndvi, params.smooth_window)
    else:
        ndvi_smoothed = centered_mean(ndvi, params.smooth_window)
    above = (ndvi_smoothed > params.ndvi_threshold) & np.isfinite(ndvi_smoothed)
    del ndvi_smoothed

    cohorts = supported_cohorts(t0_idx, params)
    if cohorts.size == 0:
        raise RuntimeError("No cohorts meet support and size requirements")
    print(f"Eligible adoption cohorts: {len(cohorts)}")

    rng = np.random.default_rng(params.seed)
    designs = build_designs(cohorts, t0_idx, above, ndvi, lst, params, rng)
    if not designs:
        raise RuntimeError("No cohort designs remain after comparison/matching filters")
    print(f"Estimable cohort designs: {len(designs)}")

    k_values = np.array(
        [k for k in range(-params.k_pre, params.k_post + 1) if k != -1],
        dtype=np.int32,
    )
    print("Estimating group-time effects...", flush=True)
    group_time = estimate_group_time(designs, t0_idx, lst, k_values)
    beta, aggregation_weight = aggregate_group_time(designs, group_time["att"])

    print("Building unit influence scores...", flush=True)
    pixel_scores = influence_scores(
        designs,
        t0_idx,
        lst,
        k_values,
        group_time,
        aggregation_weight,
        pixel_ids.size,
    )
    score_balance = np.max(
        np.abs(pixel_scores.sum(axis=0, dtype=np.float64))
    )

    active_pixel_mask = np.any(pixel_scores != 0.0, axis=1)
    pixel_cluster_scores = pixel_scores[active_pixel_mask].astype(np.float64, copy=False)
    pixel_covariance = covariance_from_scores(pixel_cluster_scores)
    pixel_se = standard_errors(pixel_covariance)

    print("Loading coordinates and constructing spatial clusters...", flush=True)
    lon, lat = load_risk_coordinates(pixel_ids)
    tile_codes: dict[int, np.ndarray] = {}
    tile_scores: dict[int, np.ndarray] = {}
    tile_covariances: dict[int, np.ndarray] = {}
    tile_se: dict[int, np.ndarray] = {}
    for meters in params.tile_meters:
        code = build_tile_codes(lon, lat, meters)
        collapsed = collapse_scores(pixel_scores, code)
        collapsed = collapsed[np.any(collapsed != 0.0, axis=1)]
        tile_codes[meters] = code
        tile_scores[meters] = collapsed
        tile_covariances[meters] = covariance_from_scores(collapsed)
        tile_se[meters] = standard_errors(tile_covariances[meters])
        print(f"  Spatial clusters at {meters} m: {collapsed.shape[0]:,}")
    del lon, lat, tile_codes, pixel_scores, pixel_cluster_scores

    cohort_scores = cohort_heterogeneity_scores(
        group_time["att"], beta, aggregation_weight
    )
    cohort_covariance = covariance_from_scores(cohort_scores)
    cohort_se = standard_errors(cohort_covariance)

    primary_tile = max(params.tile_meters)
    primary_covariance = tile_covariances[primary_tile]
    primary_se = tile_se[primary_tile]
    conservative_se = np.maximum(primary_se, cohort_se)

    critical_spatial = max(
        1.96,
        multiplier_critical_value(
            tile_scores[primary_tile], primary_se, params.bootstrap_reps, params.seed + 100
        ),
    )
    critical_cohort = max(
        1.96,
        multiplier_critical_value(
            cohort_scores, cohort_se, params.bootstrap_reps, params.seed + 200
        ),
    )
    simultaneous_halfwidth = np.maximum(
        critical_spatial * primary_se,
        critical_cohort * cohort_se,
    )

    lead_indices = np.where(k_values <= -2)[0]
    post_indices = np.where(k_values >= 0)[0]
    lead_tests = {
        "pixel": wald_test(beta, pixel_covariance, lead_indices),
        **{
            f"spatial_{meters}m": wald_test(
                beta, tile_covariances[meters], lead_indices
            )
            for meters in params.tile_meters
        },
        "adoption_month": wald_test(beta, cohort_covariance, lead_indices),
    }
    post_average = {
        f"spatial_{primary_tile}m": linear_contrast(
            beta, primary_covariance, post_indices
        ),
        "adoption_month": linear_contrast(beta, cohort_covariance, post_indices),
    }

    loco_rows, loco_min, loco_max = leave_one_cohort_out(
        designs, group_time["att"]
    )

    print("Running pre-event placebo dates...", flush=True)
    placebo_results = [
        estimate_placebo(
            shift,
            cohorts,
            t0_idx,
            above,
            ndvi,
            lst,
            params,
            np.random.default_rng(params.seed + 1000 + shift),
        )
        for shift in params.placebo_shifts
    ]

    immediate_persistent = sum(d.immediate_persistent_12 for d in designs)
    treated_total = sum(d.treated_idx.size for d in designs)
    controls_stacked = sum(d.control_idx.size for d in designs)
    unique_controls = len(np.unique(np.concatenate([d.control_idx for d in designs])))

    report_stem = f"phase5e_wp4_group_time_{params.tag}"
    report_path = REVISION_REPORT_DIR / f"{report_stem}.json"
    cohort_csv = REVISION_REPORT_DIR / f"{report_stem}_cohort_effects.csv"
    event_csv = REVISION_REPORT_DIR / f"{report_stem}_event_path.csv"
    loco_csv = REVISION_REPORT_DIR / f"{report_stem}_leave_one_cohort_out.csv"
    figure_path = FIGS_DIR / f"{report_stem}.png"
    REVISION_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    cohort_rows: list[dict] = []
    for row, design in enumerate(designs):
        for col, k_value in enumerate(k_values):
            cohort_rows.append(
                {
                    "cohort_t0": design.cohort_t0,
                    "cohort": time_label(design.cohort_t0),
                    "event_time": int(k_value),
                    "att_gt": group_time["att"][row, col],
                    "treated_change": group_time["mean_treated_change"][row, col],
                    "control_change": group_time["mean_control_change"][row, col],
                    "treated_n": int(group_time["treated_observations"][row, col]),
                    "control_n": int(group_time["control_observations"][row, col]),
                    "control_effective_n": group_time["control_effective_n"][row, col],
                    "aggregation_weight": aggregation_weight[row, col],
                }
            )
    write_rows(cohort_csv, cohort_rows)

    event_rows: list[dict] = []
    for col, k_value in enumerate(k_values):
        event_rows.append(
            {
                "event_time": int(k_value),
                "beta": beta[col],
                "se_pixel": pixel_se[col],
                **{
                    f"se_spatial_{meters}m": tile_se[meters][col]
                    for meters in params.tile_meters
                },
                "se_adoption_month": cohort_se[col],
                "se_conservative": conservative_se[col],
                "pointwise_ci_lower": beta[col] - 1.96 * conservative_se[col],
                "pointwise_ci_upper": beta[col] + 1.96 * conservative_se[col],
                "simultaneous_ci_lower": beta[col] - simultaneous_halfwidth[col],
                "simultaneous_ci_upper": beta[col] + simultaneous_halfwidth[col],
                "loco_min": loco_min[col],
                "loco_max": loco_max[col],
            }
        )
    write_rows(event_csv, event_rows)

    loco_long_rows: list[dict] = []
    for omitted, base in enumerate(loco_rows):
        valid = np.ones(len(designs), dtype=bool)
        valid[omitted] = False
        weights = np.array([d.treated_idx.size for d in designs], dtype=np.float64)
        for col, k_value in enumerate(k_values):
            finite = valid & np.isfinite(group_time["att"][:, col])
            estimate = float(
                np.average(group_time["att"][finite, col], weights=weights[finite])
            )
            loco_long_rows.append(
                {
                    **base,
                    "event_time": int(k_value),
                    "beta_leave_one_out": estimate,
                }
            )
    write_rows(loco_csv, loco_long_rows)

    plot_results(
        k_values,
        beta,
        conservative_se,
        simultaneous_halfwidth,
        loco_min,
        loco_max,
        figure_path,
        (
            f"{estimand_label}\n"
            f"Raw LST; {params.control_weighting.upper()} controls; uncertainty=max(2 km spatial, adoption-month)"
        ),
        event_axis_label,
    )

    selected_results: dict[str, dict] = {}
    for event_time in [-12, -6, -2, 0, 6, 12, 24]:
        if event_time not in k_values:
            continue
        col = int(np.where(k_values == event_time)[0][0])
        selected_results[str(event_time)] = {
            "beta": float(beta[col]),
            "se_pixel": float(pixel_se[col]),
            **{
                f"se_spatial_{meters}m": float(tile_se[meters][col])
                for meters in params.tile_meters
            },
            "se_adoption_month": float(cohort_se[col]),
            "se_conservative": float(conservative_se[col]),
            "pointwise_ci95": [
                float(beta[col] - 1.96 * conservative_se[col]),
                float(beta[col] + 1.96 * conservative_se[col]),
            ],
            "simultaneous_ci95": [
                float(beta[col] - simultaneous_halfwidth[col]),
                float(beta[col] + simultaneous_halfwidth[col]),
            ],
            "loco_range": [float(loco_min[col]), float(loco_max[col])],
        }

    cohort_summaries = []
    for design in designs:
        cohort_summaries.append(
            {
                "cohort_t0": design.cohort_t0,
                "cohort": time_label(design.cohort_t0),
                "treated_raw": design.treated_raw,
                "treated_kept": int(design.treated_idx.size),
                "immediate_persistent_12": design.immediate_persistent_12,
                "controls_initial": design.controls_initial,
                "controls_after_preperiod": design.controls_after_preperiod,
                "controls_after_state_filter": design.controls_after_state_filter,
                "controls_kept": int(design.control_idx.size),
                "match_stats": design.match_stats,
                "covariate_balance": design.covariate_balance,
            }
        )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "work_package": 4,
        "estimator": {
            "family": "group-time panel difference-in-differences",
            "framework": "Callaway-Sant'Anna group-time ATT(g,t) framework with not-yet-treated controls",
            "formula": (
                "mean(Y_t-Y_g-1 | G=g) minus weighted mean(Y_t-Y_g-1 | comparison units not treated by t)"
            ),
            "calendar_time_adjustment": (
                "Raw LST changes compare treated and controls at identical baseline and event calendar months; "
                "common calendar-time effects cancel within each ATT(g,t). No full-panel climatology is used."
            ),
            "reference_event_time": -1,
            "aggregation": "treated-cohort-size weighted separately at each event time",
            "limitations": (
                "This is the unconditional outcome-change version of the group-time estimator, "
                "not the doubly robust covariate-adjusted att_gt implementation from the did package."
            ),
        },
        "design": {
            **asdict(params),
            "estimand_label": estimand_label,
            "treatment_definition": treatment_definition,
            "uses_future_information": uses_future_information,
            "uses_future_information_in_smoothing": uses_future_smoothing,
            "persistence_used_for_treatment_selection": persistence_used,
            "outcome": "raw daytime land-surface temperature",
        },
        "sample": {
            "risk_set_pixels": int(pixel_ids.size),
            "timed_treated_any": int((t0_idx >= 0).sum()),
            "first_entry_treated_any": (
                int((t0_idx >= 0).sum()) if params.estimand == "first_entry" else None
            ),
            "sustained_onset_treated_any": (
                int((t0_idx >= 0).sum()) if params.estimand == "sustained_onset" else None
            ),
            "sustained_confirmation_treated_any": (
                int((t0_idx >= 0).sum())
                if params.estimand == "sustained_confirmation"
                else None
            ),
            "cohorts_used": len(designs),
            "treated_units_stacked": treated_total,
            "unique_treated_units": len(np.unique(np.concatenate([d.treated_idx for d in designs]))),
            "controls_stacked": controls_stacked,
            "unique_control_units": unique_controls,
            "immediately_persistent_12_months": immediate_persistent,
            "immediately_persistent_share": immediate_persistent / treated_total,
            "persistence_interpretation": persistence_interpretation,
            "cohort_summaries": cohort_summaries,
        },
        "inference": {
            "pixel_clusters": int(active_pixel_mask.sum()),
            "spatial_clusters": {
                str(meters): int(tile_scores[meters].shape[0])
                for meters in params.tile_meters
            },
            "adoption_month_clusters": len(designs),
            "primary_pointwise_rule": (
                f"maximum of {primary_tile}m spatial-block and adoption-month heterogeneity SE"
            ),
            "simultaneous_band": {
                "bootstrap_reps": params.bootstrap_reps,
                f"critical_spatial_{primary_tile}m": critical_spatial,
                "critical_adoption_month": critical_cohort,
                "halfwidth_rule": "maximum of the two multiplier-bootstrap halfwidths",
            },
            "influence_score_balance_max_abs": float(score_balance),
        },
        "diagnostics": {
            "pre_treatment_covariate_balance": summarize_balance(
                designs, params.cem_features
            ),
            "joint_lead_tests": lead_tests,
            "post_event_average": post_average,
            "placebo_dates": placebo_results,
            "leave_one_cohort_out": {
                "cohorts": len(designs),
                "event_time_min": loco_min.tolist(),
                "event_time_max": loco_max.tolist(),
            },
        },
        "results": {
            "event_time": k_values.tolist(),
            "beta": beta.tolist(),
            "se_pixel": pixel_se.tolist(),
            "se_spatial": {
                str(meters): tile_se[meters].tolist() for meters in params.tile_meters
            },
            "se_adoption_month": cohort_se.tolist(),
            "se_conservative": conservative_se.tolist(),
            "simultaneous_halfwidth": simultaneous_halfwidth.tolist(),
            "selected_event_times": selected_results,
        },
        "artifacts": {
            "report": str(report_path),
            "event_path_csv": str(event_csv),
            "cohort_effects_csv": str(cohort_csv),
            "leave_one_cohort_out_csv": str(loco_csv),
            "figure": str(figure_path),
        },
        "execution_time_seconds": round(time.time() - start, 1),
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    print("Saved WP4 artifacts:")
    print(f"  - {report_path}")
    print(f"  - {event_csv}")
    print(f"  - {cohort_csv}")
    print(f"  - {loco_csv}")
    print(f"  - {figure_path}")
    print(f"Done in {time.time() - start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
