#!/usr/bin/env python3
"""WP7 audit of the source-timed untreated-neighbor event study.

The submitted outcome changed receiver composition whenever a neighboring pixel began
its own sustained run. This audit reproduces that benchmark and makes a fixed set of
never-sustained receivers the main sensitivity. Source timing follows the preferred
strictly trailing three-month sustained-onset clock from WP4. Joint path tests are
reported as diagnostics rather than binary causal gates; average placebo contrasts and
a linear-pretrend continuation sensitivity are aligned with the average post estimand.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[1] / "reports" / "cache" / "matplotlib"),
)

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from pyproj import Transformer
from scipy.stats import chi2, norm

from phase5e_event_study_extensive import cem_reweight_controls, compute_match_features
from phase5e_wp4_group_time_event_study import (
    build_tile_codes,
    covariance_from_scores,
    load_treatment_times,
    multiplier_critical_value,
    standard_errors,
    time_label,
)
from phase6_interference_event_study import (
    T_MONTHS,
    build_grid_index,
    build_source_receiver_weights,
    compute_smoothed_ndvi,
    find_riskset_cache_meta,
    load_full_coordinates,
    load_riskset_matrices,
    summarize_array,
)
from revision_paths import REPO_DIR, REVISION_REPORT_DIR, SUBMISSION_GENERATED_DIR


REPORT_DIR = REPO_DIR / "reports"
FIGS_DIR = REPORT_DIR / "Figs"
PHASE5E_CACHE_DIR = REPORT_DIR / "cache" / "phase5e"
CACHE_DIR = REPORT_DIR / "cache" / "phase6_wp7"
TREATMENT_TAG = "wp4b_trailing3_sustained_onset"
SUBMITTED_REPORT = REPORT_DIR / "phase6_interference_event_study_report_final.json"
K = np.arange(-12, 25, dtype=np.int32)
MIN_COHORT = 50
BOOTSTRAP_REPS = 999
SEED = 123


@dataclass
class Design:
    g: int
    treated: np.ndarray
    controls: np.ndarray
    control_weights: np.ndarray
    treated_raw: int
    treated_baseline: int
    controls_initial: int
    controls_preclean: int
    controls_state_clean: int
    controls_local_clean: int
    controls_baseline: int


def ensure_dirs() -> None:
    for path in (REVISION_REPORT_DIR, SUBMISSION_GENERATED_DIR, FIGS_DIR, CACHE_DIR):
        path.mkdir(parents=True, exist_ok=True)


def fingerprint(matrix: sp.csr_matrix, t0: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in (matrix.indptr, matrix.indices, matrix.data, t0):
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()


def ring_presence(
    grid: np.ndarray,
    row_by_pid: np.ndarray,
    col_by_pid: np.ndarray,
    risk_pixels: np.ndarray,
    ring: int,
) -> sp.csr_matrix:
    risk_index = np.full(row_by_pid.size, -1, dtype=np.int32)
    risk_index[risk_pixels] = np.arange(risk_pixels.size, dtype=np.int32)
    source_row = row_by_pid[risk_pixels]
    source_col = col_by_pid[risk_pixels]
    n_rows, n_cols = grid.shape
    row_parts, col_parts = [], []
    for dr in range(-ring, ring + 1):
        for dc in range(-ring, ring + 1):
            if max(abs(dr), abs(dc)) != ring:
                continue
            valid = (
                (source_row + dr >= 0)
                & (source_row + dr < n_rows)
                & (source_col + dc >= 0)
                & (source_col + dc < n_cols)
            )
            base = np.flatnonzero(valid).astype(np.int32)
            if not base.size:
                continue
            neighbor_pid = grid[source_row[valid] + dr, source_col[valid] + dc]
            present = neighbor_pid >= 0
            base = base[present]
            cols = risk_index[neighbor_pid[present]]
            inside = cols >= 0
            if np.any(inside):
                row_parts.append(base[inside])
                col_parts.append(cols[inside])
    rows = np.concatenate(row_parts)
    cols = np.concatenate(col_parts)
    return sp.csr_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, cols)),
        shape=(risk_pixels.size, risk_pixels.size),
    )


def outcome_caches(
    weights: sp.csr_matrix,
    presence: sp.csr_matrix,
    lst: np.ndarray,
    ndvi: np.ndarray,
    t0: np.ndarray,
) -> dict[str, np.ndarray]:
    paths = {
        "dynamic_lst": CACHE_DIR / "dynamic_lst.npy",
        "dynamic_count": CACHE_DIR / "dynamic_count.npy",
        "neighbor_treated": CACHE_DIR / "neighbor_treated.npy",
        "fixed_lst": CACHE_DIR / "fixed_lst.npy",
        "fixed_ndvi": CACHE_DIR / "fixed_ndvi.npy",
        "fixed_count": CACHE_DIR / "fixed_count.npy",
    }
    meta_path = CACHE_DIR / "outcomes.json"
    matrix_hash = fingerprint(weights, t0)
    if meta_path.exists() and all(path.exists() for path in paths.values()):
        meta = json.loads(meta_path.read_text())
        if (
            meta.get("fingerprint") == matrix_hash
            and int(meta.get("n", -1)) == weights.shape[0]
            and int(meta.get("t", -1)) == T_MONTHS
        ):
            print("Reusing fingerprinted WP7 outcome caches", flush=True)
            return {key: np.load(path, mmap_mode="r") for key, path in paths.items()}

    print("Computing dynamic and fixed-receiver outcome caches", flush=True)
    started = time.time()
    dynamic_lst = np.lib.format.open_memmap(
        paths["dynamic_lst"], mode="w+", dtype=np.float32, shape=(weights.shape[0], T_MONTHS)
    )
    dynamic_count = np.lib.format.open_memmap(
        paths["dynamic_count"], mode="w+", dtype=np.uint8, shape=(weights.shape[0], T_MONTHS)
    )
    neighbor_treated = np.lib.format.open_memmap(
        paths["neighbor_treated"], mode="w+", dtype=np.uint8, shape=(weights.shape[0], T_MONTHS)
    )
    fixed_lst = np.lib.format.open_memmap(
        paths["fixed_lst"], mode="w+", dtype=np.float32, shape=(weights.shape[0], T_MONTHS)
    )
    fixed_ndvi = np.lib.format.open_memmap(
        paths["fixed_ndvi"], mode="w+", dtype=np.float32, shape=(weights.shape[0], T_MONTHS)
    )
    fixed_count = np.lib.format.open_memmap(
        paths["fixed_count"], mode="w+", dtype=np.uint8, shape=(weights.shape[0], T_MONTHS)
    )
    fixed_receiver = t0 < 0

    for month in range(T_MONTHS):
        dynamic_receiver = (t0 < 0) | (t0 > month)
        valid = dynamic_receiver & np.isfinite(lst[:, month])
        numerator = weights @ np.where(valid, lst[:, month], 0).astype(np.float32)
        denominator = weights @ valid.astype(np.float32)
        dynamic_lst[:, month] = np.divide(
            numerator,
            denominator,
            out=np.full(weights.shape[0], np.nan, dtype=np.float32),
            where=np.asarray(denominator) > 0,
        )
        dynamic_count[:, month] = np.minimum(
            np.asarray(presence @ valid.astype(np.float32)).reshape(-1), 255
        ).astype(np.uint8)
        adopted = (t0 >= 0) & (t0 <= month)
        neighbor_treated[:, month] = np.minimum(
            np.asarray(presence @ adopted.astype(np.float32)).reshape(-1), 255
        ).astype(np.uint8)

        valid_lst = fixed_receiver & np.isfinite(lst[:, month])
        numerator = weights @ np.where(valid_lst, lst[:, month], 0).astype(np.float32)
        denominator = weights @ valid_lst.astype(np.float32)
        fixed_lst[:, month] = np.divide(
            numerator,
            denominator,
            out=np.full(weights.shape[0], np.nan, dtype=np.float32),
            where=np.asarray(denominator) > 0,
        )
        fixed_count[:, month] = np.minimum(
            np.asarray(presence @ valid_lst.astype(np.float32)).reshape(-1), 255
        ).astype(np.uint8)

        valid_ndvi = fixed_receiver & np.isfinite(ndvi[:, month])
        numerator = weights @ np.where(valid_ndvi, ndvi[:, month], 0).astype(np.float32)
        denominator = weights @ valid_ndvi.astype(np.float32)
        fixed_ndvi[:, month] = np.divide(
            numerator,
            denominator,
            out=np.full(weights.shape[0], np.nan, dtype=np.float32),
            where=np.asarray(denominator) > 0,
        )
        if (month + 1) % 24 == 0 or month == T_MONTHS - 1:
            print(f"  months {month + 1}/{T_MONTHS}", flush=True)

    for array in (dynamic_lst, dynamic_count, neighbor_treated, fixed_lst, fixed_ndvi, fixed_count):
        array.flush()
    meta_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "fingerprint": matrix_hash,
                "n": weights.shape[0],
                "t": T_MONTHS,
                "treatment_clock": TREATMENT_TAG,
                "elapsed_seconds": round(time.time() - started, 1),
                "paths": {key: str(path) for key, path in paths.items()},
            },
            indent=2,
        )
    )
    return {key: np.load(path, mmap_mode="r") for key, path in paths.items()}


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> tuple[float, int]:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(valid):
        return math.nan, 0
    w = weights[valid]
    return float(np.sum(w * values[valid]) / np.sum(w)), int(valid.sum())


def balance_summary(designs: list[Design], lst: np.ndarray, ndvi: np.ndarray) -> dict:
    features = ("lst_slope", "lst_amp", "ndvi_mean", "ndvi_slope")
    rows = []
    for design in designs:
        treated = compute_match_features(
            lst, ndvi, design.treated, design.g - 12, design.g - 1
        )
        controls = compute_match_features(
            lst, ndvi, design.controls, design.g - 12, design.g - 1
        )
        for feature in features:
            value_t = treated[feature]
            value_c = controls[feature]
            valid_t = np.isfinite(value_t)
            valid_c = np.isfinite(value_c) & (design.control_weights > 0)
            if valid_t.sum() < 2 or valid_c.sum() < 2:
                continue
            weights = design.control_weights[valid_c]
            weights = weights / weights.sum()
            mean_t = float(np.mean(value_t[valid_t]))
            mean_c = float(np.sum(weights * value_c[valid_c]))
            variance_t = float(np.var(value_t[valid_t], ddof=1))
            variance_c = float(np.sum(weights * (value_c[valid_c] - mean_c) ** 2))
            scale = math.sqrt(max((variance_t + variance_c) / 2, 0))
            if scale > 0:
                rows.append(
                    {
                        "cohort_t0": design.g,
                        "feature": feature,
                        "smd": (mean_t - mean_c) / scale,
                    }
                )
    absolute = np.abs([row["smd"] for row in rows])
    return {
        "features": list(features),
        "cohort_feature_rows": rows,
        "mean_absolute_smd": float(np.mean(absolute)) if len(absolute) else None,
        "median_absolute_smd": float(np.median(absolute)) if len(absolute) else None,
        "maximum_absolute_smd": float(np.max(absolute)) if len(absolute) else None,
    }


def make_designs(
    t0: np.ndarray,
    local_first: np.ndarray,
    outcome: np.ndarray,
    neighbor_treated: np.ndarray,
    above: np.ndarray,
    lst: np.ndarray,
    ndvi: np.ndarray,
    weighting: str,
    cem_bins: int,
    min_cohort: int,
) -> tuple[list[Design], dict]:
    supported = (t0 >= 12) & (t0 <= T_MONTHS - 25)
    candidate = supported & local_first
    baseline_complete = np.zeros(t0.size, dtype=bool)
    index = np.flatnonzero(candidate)
    baseline_complete[index] = np.isfinite(outcome[index, t0[index] - 1])
    complete_candidate = candidate & baseline_complete
    designs = []
    treated_after_common_support = 0
    cohorts_after_common_support = 0

    for cohort_value in np.unique(t0[complete_candidate]):
        g = int(cohort_value)
        treated_raw = np.flatnonzero(candidate & (t0 == g)).astype(np.int32)
        treated = treated_raw[np.isfinite(outcome[treated_raw, g - 1])]
        controls = np.flatnonzero((t0 > g - 1) & (t0 != g)).astype(np.int32)
        initial = int(controls.size)
        controls = controls[above[controls, g - 12 : g].sum(axis=1) == 0]
        preclean = int(controls.size)
        controls = controls[(~above[controls, g - 1]) & (~above[controls, g])]
        state_clean = int(controls.size)
        controls = controls[neighbor_treated[controls, g - 1] == 0]
        local_clean = int(controls.size)
        controls = controls[np.isfinite(outcome[controls, g - 1])]
        control_baseline = int(controls.size)
        treated_baseline = int(treated.size)

        if weighting == "cem" and treated.size and controls.size:
            treated, controls, weights, _match_info = cem_reweight_controls(
                treated,
                controls,
                lst,
                ndvi,
                g - 12,
                g - 1,
                ("lst_slope", "lst_amp", "ndvi_mean", "ndvi_slope"),
                cem_bins,
                12,
            )
        else:
            weights = np.ones(controls.size, dtype=np.float64)
        if treated.size and controls.size:
            treated_after_common_support += int(treated.size)
            cohorts_after_common_support += 1
        if treated.size < min_cohort or controls.size == 0:
            continue
        designs.append(
            Design(
                g=g,
                treated=treated.astype(np.int32),
                controls=controls.astype(np.int32),
                control_weights=weights.astype(np.float64),
                treated_raw=int(treated_raw.size),
                treated_baseline=treated_baseline,
                controls_initial=initial,
                controls_preclean=preclean,
                controls_state_clean=state_clean,
                controls_local_clean=local_clean,
                controls_baseline=control_baseline,
            )
        )

    attrition = {
        "timed_treated_any": int(np.sum(t0 >= 0)),
        "full_event_window_support": int(np.sum(supported)),
        "local_first_with_support": int(np.sum(candidate)),
        "local_first_with_finite_baseline": int(np.sum(complete_candidate)),
        "treated_after_weighting_and_common_support": int(treated_after_common_support),
        "cohorts_after_weighting_and_common_support": int(cohorts_after_common_support),
        "cohorts_used": len(designs),
        "treated_after_weighting_and_cohort_gate": int(sum(x.treated.size for x in designs)),
        "unique_controls_used": int(
            np.unique(np.concatenate([x.controls for x in designs])).size if designs else 0
        ),
        "stacked_controls_used": int(sum(x.controls.size for x in designs)),
        "minimum_treated_per_cohort": int(min_cohort),
        "pre_treatment_source_balance": balance_summary(designs, lst, ndvi),
    }
    return designs, attrition


def group_time(
    designs: list[Design],
    outcome: np.ndarray,
    t0: np.ndarray,
    neighbor_treated: np.ndarray,
) -> dict[str, np.ndarray]:
    shape = (len(designs), K.size)
    att = np.full(shape, np.nan)
    mean_t = np.full(shape, np.nan)
    mean_c = np.full(shape, np.nan)
    for row, design in enumerate(designs):
        baseline_t = outcome[design.treated, design.g - 1].astype(np.float64)
        baseline_c = outcome[design.controls, design.g - 1].astype(np.float64)
        control_t0 = t0[design.controls]
        for col, event_time in enumerate(K):
            month = design.g + int(event_time)
            change_t = outcome[design.treated, month].astype(np.float64) - baseline_t
            valid_t = np.isfinite(change_t)
            if np.any(valid_t):
                mean_t[row, col] = float(np.mean(change_t[valid_t]))
            change_c = outcome[design.controls, month].astype(np.float64) - baseline_c
            eligible = (control_t0 > month) & (neighbor_treated[design.controls, month] == 0)
            mean_c[row, col], _ = weighted_mean(
                change_c, np.where(eligible, design.control_weights, 0)
            )
            if np.isfinite(mean_t[row, col]) and np.isfinite(mean_c[row, col]):
                att[row, col] = mean_t[row, col] - mean_c[row, col]
    cohort_weight = np.array([x.treated.size for x in designs], dtype=np.float64)
    valid = np.isfinite(att)
    raw = valid * cohort_weight[:, None]
    denominator = raw.sum(axis=0)
    aggregation = np.divide(raw, denominator[None, :], out=np.zeros_like(raw), where=denominator[None, :] > 0)
    beta = np.sum(np.where(valid, att, 0) * aggregation, axis=0)
    beta[denominator == 0] = np.nan
    return {"att": att, "mean_t": mean_t, "mean_c": mean_c, "aggregation": aggregation, "beta": beta}


def influence(
    designs: list[Design],
    outcome: np.ndarray,
    t0: np.ndarray,
    neighbor_treated: np.ndarray,
    group: dict[str, np.ndarray],
    n_units: int,
) -> np.ndarray:
    scores = np.zeros((n_units, K.size), dtype=np.float32)
    for row, design in enumerate(designs):
        baseline_t = outcome[design.treated, design.g - 1].astype(np.float64)
        baseline_c = outcome[design.controls, design.g - 1].astype(np.float64)
        control_t0 = t0[design.controls]
        for col, event_time in enumerate(K):
            weight_g = float(group["aggregation"][row, col])
            if weight_g == 0 or not np.isfinite(group["mean_t"][row, col]) or not np.isfinite(group["mean_c"][row, col]):
                continue
            month = design.g + int(event_time)
            change_t = outcome[design.treated, month].astype(np.float64) - baseline_t
            valid_t = np.isfinite(change_t)
            if np.any(valid_t):
                ids = design.treated[valid_t]
                value = weight_g * (change_t[valid_t] - group["mean_t"][row, col]) / valid_t.sum()
                scores[ids, col] += value.astype(np.float32)
            change_c = outcome[design.controls, month].astype(np.float64) - baseline_c
            valid_c = (
                (control_t0 > month)
                & (neighbor_treated[design.controls, month] == 0)
                & np.isfinite(change_c)
                & (design.control_weights > 0)
            )
            if np.any(valid_c):
                weights = design.control_weights[valid_c]
                ids = design.controls[valid_c]
                value = (
                    -weight_g
                    * weights / weights.sum()
                    * (change_c[valid_c] - group["mean_c"][row, col])
                )
                scores[ids, col] += value.astype(np.float32)
    return scores


def collapse(scores: np.ndarray, codes: np.ndarray) -> np.ndarray:
    groups = int(codes.max()) + 1
    result = np.empty((groups, scores.shape[1]), dtype=np.float64)
    for col in range(scores.shape[1]):
        result[:, col] = np.bincount(codes, weights=scores[:, col], minlength=groups)
    return result


def wald(beta: np.ndarray, covariance: np.ndarray, index: np.ndarray) -> dict:
    b = beta[index]
    v = covariance[np.ix_(index, index)]
    finite = np.isfinite(b) & np.isfinite(np.diag(v))
    b = b[finite]
    v = v[np.ix_(finite, finite)]
    rank = int(np.linalg.matrix_rank(v)) if b.size else 0
    if rank == 0:
        return {"statistic": None, "df": 0, "p_value": None}
    statistic = float(b @ np.linalg.pinv(v) @ b)
    return {"statistic": statistic, "df": rank, "p_value": float(chi2.sf(statistic, rank))}


def contrast(beta: np.ndarray, covariance: np.ndarray, index: np.ndarray) -> dict:
    weights = np.zeros(beta.size)
    weights[index] = 1 / index.size
    estimate = float(weights @ beta)
    se = math.sqrt(max(float(weights @ covariance @ weights), 0))
    return {
        "estimate": estimate,
        "se": se,
        "ci95": [estimate - 1.96 * se, estimate + 1.96 * se],
        "p_value": float(2 * norm.sf(abs(estimate / se))) if se else None,
    }


def linear_pretrend_sensitivity(
    beta: np.ndarray,
    covariance: np.ndarray,
    lead_index: np.ndarray,
    post_index: np.ndarray,
) -> dict:
    """Subtract a GLS linear differential trend constrained through k=-1.

    This is a deliberately transparent one-step-up sensitivity, not a corrected causal
    estimate. It asks whether the average post contrast remains after continuing the
    linear component of the estimated pre-event path beyond the reference month.
    """
    x = (K[lead_index] + 1).astype(np.float64)
    lead_covariance = covariance[np.ix_(lead_index, lead_index)]
    precision = np.linalg.pinv(lead_covariance)
    denominator = float(x @ precision @ x)
    if not np.isfinite(denominator) or denominator <= 0:
        return {
            "method": "GLS linear lead trend constrained through k=-1",
            "error": "singular pretrend projection",
        }
    slope_weights = precision @ x / denominator
    slope = float(slope_weights @ beta[lead_index])
    slope_se = math.sqrt(max(float(slope_weights @ lead_covariance @ slope_weights), 0))
    mean_post_distance = float(np.mean(K[post_index] + 1))
    counterfactual_average = slope * mean_post_distance

    weights = np.zeros(beta.size, dtype=np.float64)
    weights[post_index] = 1 / post_index.size
    weights[lead_index] -= mean_post_distance * slope_weights
    adjusted = float(weights @ beta)
    adjusted_se = math.sqrt(max(float(weights @ covariance @ weights), 0))
    return {
        "method": "GLS linear lead trend constrained through k=-1",
        "lead_slope_per_month": slope,
        "lead_slope_se": slope_se,
        "mean_post_event_distance_from_reference": mean_post_distance,
        "projected_no-event_post_average": counterfactual_average,
        "adjusted_post_average": adjusted,
        "adjusted_post_se": adjusted_se,
        "adjusted_post_ci95": [
            adjusted - 1.96 * adjusted_se,
            adjusted + 1.96 * adjusted_se,
        ],
        "adjusted_post_p_value": (
            float(2 * norm.sf(abs(adjusted / adjusted_se))) if adjusted_se else None
        ),
        "interpretation": (
            "sensitivity to continuation of the estimated linear pre-event component; "
            "not a corrected causal estimate"
        ),
    }


def placebo(
    designs: list[Design],
    outcome: np.ndarray,
    t0: np.ndarray,
    neighbor_treated: np.ndarray,
) -> list[dict]:
    results = []
    for shift in (6, 12):
        effects, sizes = [], []
        for design in designs:
            anchor = design.g - shift
            if anchor - 1 < 0:
                continue
            row = np.full(shift, np.nan)
            baseline_t = outcome[design.treated, anchor - 1].astype(np.float64)
            baseline_c = outcome[design.controls, anchor - 1].astype(np.float64)
            for col in range(shift):
                month = anchor + col
                change_t = outcome[design.treated, month].astype(np.float64) - baseline_t
                change_c = outcome[design.controls, month].astype(np.float64) - baseline_c
                eligible = (t0[design.controls] > month) & (neighbor_treated[design.controls, month] == 0)
                mean_c, _ = weighted_mean(change_c, np.where(eligible, design.control_weights, 0))
                if np.any(np.isfinite(change_t)) and np.isfinite(mean_c):
                    row[col] = float(np.nanmean(change_t) - mean_c)
            if np.isfinite(row).all():
                effects.append(row)
                sizes.append(design.treated.size)
        matrix = np.vstack(effects)
        weights = np.asarray(sizes, dtype=np.float64)
        weights /= weights.sum()
        beta = np.sum(matrix * weights[:, None], axis=0)
        scores = weights[:, None] * (matrix - beta[None, :])
        covariance = covariance_from_scores(scores)
        index = np.arange(shift)
        results.append(
            {
                "shift_months": shift,
                "cohorts": len(effects),
                "beta": beta.tolist(),
                "joint_test_adoption_month": wald(beta, covariance, index),
                "average_pseudo_post": contrast(beta, covariance, index),
            }
        )
    return results


def leave_one_out(designs: list[Design], group: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    att = group["att"]
    sizes = np.array([x.treated.size for x in designs], dtype=np.float64)
    paths = np.full_like(att, np.nan)
    for omit in range(len(designs)):
        valid = np.isfinite(att)
        valid[omit] = False
        raw = valid * sizes[:, None]
        denominator = raw.sum(axis=0)
        paths[omit] = np.divide(
            np.sum(np.where(valid, att, 0) * raw, axis=0),
            denominator,
            out=np.full(K.size, np.nan),
            where=denominator > 0,
        )
    return np.nanmin(paths, axis=0), np.nanmax(paths, axis=0)


def estimate(
    name: str,
    outcome: np.ndarray,
    t0: np.ndarray,
    local_first: np.ndarray,
    neighbor_treated: np.ndarray,
    above: np.ndarray,
    lst: np.ndarray,
    ndvi: np.ndarray,
    tile_codes: dict[int, np.ndarray],
    weighting: str,
    cem_bins: int,
    min_cohort: int,
) -> tuple[dict, list[Design]]:
    print(f"Estimating {name}", flush=True)
    designs, attrition = make_designs(
        t0, local_first, outcome, neighbor_treated, above, lst, ndvi,
        weighting, cem_bins, min_cohort,
    )
    if not designs:
        return {"name": name, "error": "no estimable cohorts", "attrition": attrition}, []
    group = group_time(designs, outcome, t0, neighbor_treated)
    scores = influence(designs, outcome, t0, neighbor_treated, group, t0.size)
    covariance = {"source_pixel": covariance_from_scores(scores)}
    clusters = {"source_pixel": scores.astype(np.float64)}
    for meters, codes in tile_codes.items():
        clusters[f"spatial_{meters}m"] = collapse(scores, codes)
        covariance[f"spatial_{meters}m"] = covariance_from_scores(clusters[f"spatial_{meters}m"])
    cohort_scores = group["aggregation"] * np.where(
        np.isfinite(group["att"]), group["att"] - group["beta"][None, :], 0
    )
    covariance["adoption_month"] = covariance_from_scores(cohort_scores)
    clusters["adoption_month"] = cohort_scores
    se = {key: standard_errors(value) for key, value in covariance.items()}
    conservative_se = np.maximum(se["spatial_4000m"], se["adoption_month"])
    critical_spatial = multiplier_critical_value(
        clusters["spatial_4000m"], se["spatial_4000m"], BOOTSTRAP_REPS, SEED + 40
    )
    critical_cohort = multiplier_critical_value(
        cohort_scores, se["adoption_month"], BOOTSTRAP_REPS, SEED + 80
    )
    simultaneous = np.maximum(
        critical_spatial * se["spatial_4000m"],
        critical_cohort * se["adoption_month"],
    )
    lead_index = np.flatnonzero((K >= -12) & (K <= -2))
    post_index = np.flatnonzero((K >= 0) & (K <= 24))
    loco_min, loco_max = leave_one_out(designs, group)
    reference = int(np.where(K == -1)[0][0])
    group["beta"][reference] = 0
    conservative_se[reference] = 0
    simultaneous[reference] = 0
    result = {
        "name": name,
        "receiver_definition": "dynamic untreated" if "dynamic" in name else "fixed never-sustained",
        "control_weighting": weighting,
        "cem_bins": int(cem_bins),
        "minimum_treated_per_cohort": int(min_cohort),
        "attrition": attrition,
        "event_time": K.tolist(),
        "beta": group["beta"].tolist(),
        "se": {key: value.tolist() for key, value in se.items()},
        "se_conservative": conservative_se.tolist(),
        "simultaneous_halfwidth": simultaneous.tolist(),
        "joint_lead_tests": {
            "spatial_4000m": wald(group["beta"], covariance["spatial_4000m"], lead_index),
            "adoption_month": wald(group["beta"], covariance["adoption_month"], lead_index),
        },
        "lead_path_summary": {
            "point_estimate_range": [
                float(np.nanmin(group["beta"][lead_index])),
                float(np.nanmax(group["beta"][lead_index])),
            ],
            "months_whose_simultaneous_interval_excludes_zero": [
                int(K[index])
                for index in lead_index
                if (
                    group["beta"][index] - simultaneous[index] > 0
                    or group["beta"][index] + simultaneous[index] < 0
                )
            ],
        },
        "post_average": {
            "spatial_4000m": contrast(group["beta"], covariance["spatial_4000m"], post_index),
            "adoption_month": contrast(group["beta"], covariance["adoption_month"], post_index),
        },
        "linear_pretrend_sensitivity": {
            "spatial_4000m": linear_pretrend_sensitivity(
                group["beta"], covariance["spatial_4000m"], lead_index, post_index
            ),
            "adoption_month": linear_pretrend_sensitivity(
                group["beta"], covariance["adoption_month"], lead_index, post_index
            ),
        },
        "placebo_dates": placebo(designs, outcome, t0, neighbor_treated),
        "selected_event_times": {
            str(event_time): {
                "beta": float(group["beta"][np.where(K == event_time)[0][0]]),
                "se_conservative": float(conservative_se[np.where(K == event_time)[0][0]]),
            }
            for event_time in (0, 12, 24)
        },
        "cohort_att": group["att"].tolist(),
        "cohorts": [
            {
                "cohort_t0": design.g,
                "cohort": time_label(design.g),
                "treated_raw": design.treated_raw,
                "treated_baseline": design.treated_baseline,
                "treated_used": int(design.treated.size),
                "controls_used": int(design.controls.size),
            }
            for design in designs
        ],
        "leave_one_cohort_out": {"minimum": loco_min.tolist(), "maximum": loco_max.tolist()},
    }
    return result, designs


def sample_geometry(
    designs: list[Design],
    t0: np.ndarray,
    rings: dict[int, sp.csr_matrix],
    presence: sp.csr_matrix,
    lon: np.ndarray,
    lat: np.ndarray,
    dx_m: float,
    dy_m: float,
) -> tuple[dict, np.ndarray, np.ndarray]:
    sources = np.unique(np.concatenate([x.treated for x in designs]))
    fixed = t0 < 0
    pairs = presence[sources].tocoo()
    receivers = np.unique(pairs.col[fixed[pairs.col]])
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32640", always_xy=True)
    east, north = transformer.transform(lon[sources], lat[sources])
    ring_output = {}
    for ring, matrix in rings.items():
        counts = np.asarray(matrix[sources] @ fixed.astype(np.float32)).reshape(-1)
        distance = [
            math.hypot(dx_m * dc, dy_m * dr)
            for dr in range(-ring, ring + 1)
            for dc in range(-ring, ring + 1)
            if max(abs(dr), abs(dc)) == ring
        ]
        ring_output[f"ring{ring}"] = {
            "metric_distance_m": [float(min(distance)), float(max(distance))],
            "theoretical_pixels": 8 * ring,
            "fixed_receiver_count": summarize_array(counts),
        }
    return (
        {
            "treated_sources": int(sources.size),
            "unique_fixed_receivers": int(receivers.size),
            "source_longitude_range": [float(lon[sources].min()), float(lon[sources].max())],
            "source_latitude_range": [float(lat[sources].min()), float(lat[sources].max())],
            "source_bbox_width_km": float((np.max(east) - np.min(east)) / 1000),
            "source_bbox_height_km": float((np.max(north) - np.min(north)) / 1000),
            "rings": ring_output,
        },
        sources,
        receivers,
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tex_p(value: float) -> str:
    return r"$<0.001$" if float(value) < 0.001 else f"{float(value):.3f}"


def write_artifacts(
    report: dict,
    preferred: dict,
    variants: list[dict],
    submitted: dict,
    geometry: dict,
    sources: np.ndarray,
    receivers: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
) -> None:
    figure_path = FIGS_DIR / "wp7_untreated_neighbor_audit.png"
    figure, axes = plt.subplots(1, 3, figsize=(17.2, 5.3))
    event_time = np.asarray(preferred["event_time"])
    paired_allowed = next(
        item for item in variants if item["name"] == "trailing_fixed_cem3_min25"
    )
    strict = next(
        item for item in variants if item["name"] == "trailing_fixed_cem3_strict_min25"
    )
    allowed_beta = np.asarray(paired_allowed["beta"])
    allowed_half = np.asarray(paired_allowed["simultaneous_halfwidth"])
    strict_beta = np.asarray(strict["beta"])
    strict_half = np.asarray(strict["simultaneous_halfwidth"])
    mask = event_time != -1
    axes[0].fill_between(event_time[mask], allowed_beta[mask]-allowed_half[mask], allowed_beta[mask]+allowed_half[mask], color="#90caf9", alpha=.45)
    axes[0].fill_between(event_time[mask], strict_beta[mask]-strict_half[mask], strict_beta[mask]+strict_half[mask], color="#ffcc80", alpha=.28)
    axes[0].plot(event_time[mask], allowed_beta[mask], "o-", color="#0d47a1", markersize=3, label="Same-month episodes allowed")
    axes[0].plot(event_time[mask], strict_beta[mask], "s--", color="#ef6c00", markersize=2.8, linewidth=1.2, label="Same-month sources excluded")
    axes[0].axhline(0, color="black", linestyle="--", linewidth=.8)
    axes[0].axvline(-.5, color="gray", linestyle=":", linewidth=.8)
    axes[0].set(title="A. Same-month establishment sensitivity", xlabel="Months from source onset", ylabel="Neighbor LST contrast (°C)")
    axes[0].legend(fontsize=7.2, loc="lower left")

    submitted_k = np.asarray(submitted["results"]["k"])
    submitted_beta = np.asarray(submitted["results"]["beta"], dtype=np.float64)
    submitted_post = (submitted_k >= 0) & (submitted_k <= 24)
    labels = ["Moving receiver, centered/100"]
    values = [float(np.mean(submitted_beta[submitted_post]))]
    errors = [math.nan]
    short_labels = {
        "trailing_dynamic_unweighted_min50": "Dynamic, unweighted/50",
        "trailing_fixed_unweighted_min50": "Fixed, unweighted/50",
        "trailing_fixed_cem3_min50": "Fixed, CEM-3/50",
        "trailing_fixed_cem5_min50": "Fixed, CEM-5/50",
        "trailing_fixed_cem5_min25": "Fixed, CEM-5/25",
        "trailing_fixed_cem3_min25": "Fixed, CEM-3/25",
        "trailing_fixed_cem3_strict_min25": "Strict, CEM-3/25",
    }
    for item in variants:
        if "error" in item:
            continue
        labels.append(short_labels[item["name"]])
        values.append(item["post_average"]["spatial_4000m"]["estimate"])
        errors.append(1.96 * item["post_average"]["spatial_4000m"]["se"])
    positions = np.arange(len(values))
    axes[1].barh(positions, values, color=["#9e9e9e"] + ["#42a5f5"]*(len(values)-1))
    for position in range(1, len(values)):
        axes[1].errorbar(values[position], position, xerr=errors[position], fmt="none", color="black", capsize=3)
    axes[1].axvline(0, color="black", linewidth=.8)
    axes[1].set_yticks(positions, labels, fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set(title="B. Average months 0–24", xlabel="Neighbor LST contrast (°C)")

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32640", always_xy=True)
    rec_e, rec_n = transformer.transform(lon[receivers], lat[receivers])
    src_e, src_n = transformer.transform(lon[sources], lat[sources])
    if receivers.size > 40000:
        keep = np.random.default_rng(SEED).choice(receivers.size, 40000, replace=False)
        rec_e, rec_n = np.asarray(rec_e)[keep], np.asarray(rec_n)[keep]
    axes[2].hexbin(
        np.asarray(rec_e)/1000,
        np.asarray(rec_n)/1000,
        gridsize=65,
        mincnt=1,
        cmap="Blues",
        alpha=.65,
    )
    axes[2].scatter(np.asarray(src_e)/1000, np.asarray(src_n)/1000, s=5, color="#c62828", alpha=.7, label="Sources")
    axes[2].set(title="C. Estimating-sample geography", xlabel="UTM east (km)", ylabel="UTM north (km)")
    axes[2].set_aspect("equal", adjustable="box")
    axes[2].legend(fontsize=8)
    figure.suptitle("Source-timed untreated-neighbor diagnostics", weight="bold")
    figure.tight_layout()
    figure.savefig(figure_path, dpi=190, bbox_inches="tight")
    plt.close(figure)

    submitted_rows = [
        ("Timed sustained-onset sources", submitted["data"]["treated_any"]),
        ("Full event-window support", submitted["data"]["treated_supported"]),
        ("Local-first with support", submitted["data"]["treated_local_first_supported"]),
        ("Minimum-cohort and estimator filters", submitted["data"]["treated_units_used_total"]),
    ]
    attrition = preferred["attrition"]
    tex = [
        "% Auto-generated by scripts/phase6_wp7_untreated_neighbor_audit.py.",
        "% Do not edit numerical values by hand.",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Moving-receiver benchmark sample attrition. This benchmark uses a centered three-month smoother and a 100-source cohort minimum.}",
        r"\label{tab:wp7-submitted-attrition}",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Stage & Sources \\",
        r"\midrule",
    ]
    tex += [f"{label} & {value:,} \\\\" for label, value in submitted_rows]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    tex += [
        r"\begin{newrevision}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Fixed-receiver/CEM sample attrition. Source timing uses a trailing three-month sustained-run onset; fixed receivers never begin such a run during the panel. Full event-window support means that the dated onset permits every calendar month from $k=-12$ through $k=+24$ within the 141-month panel; it does not require nonmissing outcomes in every event month.}",
        r"\label{tab:wp7-revised-attrition}",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Stage & Sources or units \\",
        r"\midrule",
        f"Timed sustained-onset sources & {attrition['timed_treated_any']:,} \\\\",
        f"Full calendar-window timing support & {attrition['full_event_window_support']:,} \\\\",
        f"Local-first with calendar-window support & {attrition['local_first_with_support']:,} \\\\",
        f"Finite fixed-receiver baseline & {attrition['local_first_with_finite_baseline']:,} \\\\",
        f"CEM common support (before cohort-size gate) & {attrition['treated_after_weighting_and_common_support']:,} \\\\",
        f"CEM support in cohorts with at least 50 sources & {attrition['treated_after_weighting_and_cohort_gate']:,} \\\\",
        f"Final estimator source sample (no further source filter) & {attrition['treated_after_weighting_and_cohort_gate']:,} \\\\",
        f"Unique comparison sources & {attrition['unique_controls_used']:,} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\end{newrevision}",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Untreated-neighbor specification sensitivity. Estimates are in \degC{} and the average spans event months 0--24. CEM3 and CEM5 denote three-bin and five-bin coarsened exact matching; Min50 and Min25 denote source-cohort minima of 50 and 25. Lead tests use adoption-month heterogeneity covariance.}",
        r"\label{tab:wp7-specifications}",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Specification & Sources & Cohorts & Mean $|\mathrm{SMD}|$ & $k=0$ & $k=12$ & Avg. $0{:}24$ & Lead $p$ \\",
        r"\midrule",
    ]
    for item in variants:
        if "error" in item:
            continue
        label = item["name"].replace("_", " ").title().replace("Cem", "CEM")
        if item["name"] == report["preferred_variant"]:
            label = r"\textbf{" + label + "}"
        mean_smd = item["attrition"]["pre_treatment_source_balance"]["mean_absolute_smd"]
        tex.append(
            f"{label} & {item['attrition']['treated_after_weighting_and_cohort_gate']:,} & "
            f"{item['attrition']['cohorts_used']} & {mean_smd:.3f} & "
            f"{item['selected_event_times']['0']['beta']:+.3f} & "
            f"{item['selected_event_times']['12']['beta']:+.3f} & "
            f"{item['post_average']['spatial_4000m']['estimate']:+.3f} & "
            f"{tex_p(item['joint_lead_tests']['adoption_month']['p_value'])} \\\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    tex += [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Interpretation of lead and placebo diagnostics. Joint tests assess the entire event-time path, whereas average placebo tests target the mean pseudo-post contrast. The paired rows hold CEM granularity and the 25-source cohort minimum fixed.}",
        r"\label{tab:wp7-diagnostic-interpretation}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Design & Sources & Spatial lead $p$ & Month lead $p$ & 6-mo joint / avg. $p$ & 12-mo joint / avg. $p$ & Avg. $0{:}24$ \\",
        r"\midrule",
    ]
    for label, item in (
        ("Same-month episodes allowed", paired_allowed),
        ("Same-month sources excluded", strict),
    ):
        placebo_by_shift = {row["shift_months"]: row for row in item["placebo_dates"]}
        tex.append(
            f"{label} & {item['attrition']['treated_after_weighting_and_cohort_gate']:,} & "
            f"{tex_p(item['joint_lead_tests']['spatial_4000m']['p_value'])} & "
            f"{tex_p(item['joint_lead_tests']['adoption_month']['p_value'])} & "
            f"{tex_p(placebo_by_shift[6]['joint_test_adoption_month']['p_value'])} / "
            f"{tex_p(placebo_by_shift[6]['average_pseudo_post']['p_value'])} & "
            f"{tex_p(placebo_by_shift[12]['joint_test_adoption_month']['p_value'])} / "
            f"{tex_p(placebo_by_shift[12]['average_pseudo_post']['p_value'])} & "
            f"{item['post_average']['spatial_4000m']['estimate']:+.3f} \\\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}", ""]
    tex += [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Linear-pretrend continuation sensitivity. The GLS lead slope is constrained through the normalized reference month $k=-1$ and extrapolated through months 0--24. The adjusted contrast is a sensitivity to continuation of that linear component, not a corrected causal estimate.}",
        r"\label{tab:wp7-linear-pretrend}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Design & Raw avg. $0{:}24$ & Lead slope/month & Projected no-event avg. & Adjusted avg. (95\% CI) \\",
        r"\midrule",
    ]
    for label, item in (
        ("Preferred CEM-3/minimum 50", preferred),
        ("Strict local-first CEM-3/minimum 25", strict),
    ):
        sensitivity = item["linear_pretrend_sensitivity"]["spatial_4000m"]
        ci = sensitivity["adjusted_post_ci95"]
        tex.append(
            f"{label} & {item['post_average']['spatial_4000m']['estimate']:+.3f} & "
            f"{sensitivity['lead_slope_per_month']:+.3f} & "
            f"{sensitivity['projected_no-event_post_average']:+.3f} & "
            f"{sensitivity['adjusted_post_average']:+.3f} "
            f"({ci[0]:+.3f}, {ci[1]:+.3f}) \\\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}", ""]
    neighbor_ndvi = report["fixed_receiver_neighbor_ndvi"]
    tex += [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Preferred fixed-receiver outcome diagnostics. LST is measured in \degC{} and NDVI in index units. A changing receiver NDVI path indicates that excluding sustained receiver adoption does not hold receiver vegetation constant.}",
        r"\label{tab:wp7-outcome-diagnostics}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Outcome & $k=0$ & $k=12$ & Avg. $0{:}24$ & Spatial lead $p$ \\",
        r"\midrule",
        f"Fixed-receiver LST & {preferred['selected_event_times']['0']['beta']:+.3f} & "
        f"{preferred['selected_event_times']['12']['beta']:+.3f} & "
        f"{preferred['post_average']['spatial_4000m']['estimate']:+.3f} & "
        f"{tex_p(preferred['joint_lead_tests']['spatial_4000m']['p_value'])} \\\\",
        f"Fixed-receiver NDVI & {neighbor_ndvi['selected_event_times']['0']['beta']:+.3f} & "
        f"{neighbor_ndvi['selected_event_times']['12']['beta']:+.3f} & "
        f"{neighbor_ndvi['post_average']['spatial_4000m']['estimate']:+.3f} & "
        f"{tex_p(neighbor_ndvi['joint_lead_tests']['spatial_4000m']['p_value'])} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    tex += [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Fixed-receiver geometry for the preferred estimating sample.}",
        r"\label{tab:wp7-receiver-geometry}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Ring & Distance (m) & Potential pixels & Mean fixed receivers & Median \\",
        r"\midrule",
    ]
    for ring in (1, 2, 3):
        row = geometry["rings"][f"ring{ring}"]
        lo, hi = row["metric_distance_m"]
        tex.append(
            f"{ring} & {lo:.0f}--{hi:.0f} & {row['theoretical_pixels']} & "
            f"{row['fixed_receiver_count']['mean']:.1f} & {row['fixed_receiver_count']['median']:.1f} \\\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    tex_path = SUBMISSION_GENERATED_DIR / "wp7_untreated_neighbor_summary.tex"
    tex_path.write_text("\n".join(tex))

    average = preferred["post_average"]["spatial_4000m"]
    placebos = {item["shift_months"]: item for item in preferred["placebo_dates"]}
    strict_average = strict["post_average"]["spatial_4000m"]
    strict_placebos = {item["shift_months"]: item for item in strict["placebo_dates"]}
    preferred_pretrend = preferred["linear_pretrend_sensitivity"]["spatial_4000m"]
    strict_pretrend = strict["linear_pretrend_sensitivity"]["spatial_4000m"]
    markdown_path = REVISION_REPORT_DIR / "wp7_untreated_neighbor_audit.md"
    markdown_path.write_text(
        f"""# WP7 untreated-neighbor event-study audit

## Decision

WP7 provides suggestive but not definitive evidence of neighborhood cooling. Joint path diagnostics are not treated as binary causal gates: they test exact equality of an entire path and can reject gradual exposure or timing mismatch. The negative post-onset averages recur, the strict local-first leads are compatible with zero, and average placebo contrasts are null. Definitive causal attribution is nevertheless prevented by retrospective sustained-source timing, changing receiver NDVI, nonrandom local establishment, and possible local time-varying shocks.

## Submitted composition change and attrition

The submitted dynamic outcome removed receivers in their own adoption month. Mean contributing receivers fell from {submitted['data']['treated_used_baseline_untreated_receivers']['mean']:.1f} at k=-1 to {submitted['data']['treated_used_k0_untreated_receivers']['mean']:.1f} at k=0. Its exact funnel was {submitted['data']['treated_any']:,} timed sources, {submitted['data']['treated_supported']:,} with full support, {submitted['data']['treated_local_first_supported']:,} local-first sources, and {submitted['data']['treated_units_used_total']:,} used sources in {submitted['data']['cohorts_used']} cohorts.

## Preferred fixed-receiver result

The preferred trailing-three-month/CEM-3 specification retains {attrition['treated_after_weighting_and_cohort_gate']:,} treated sources in {attrition['cohorts_used']} cohorts and {attrition['unique_controls_used']:,} unique comparison sources. Its mean absolute pre-treatment source SMD is {attrition['pre_treatment_source_balance']['mean_absolute_smd']:.3f}. The contrast is {preferred['selected_event_times']['0']['beta']:+.3f} deg C at k=0, {preferred['selected_event_times']['12']['beta']:+.3f} deg C at k=12, and averages {average['estimate']:+.3f} deg C over k=0,...,24 (4 km 95% CI {average['ci95'][0]:+.3f} to {average['ci95'][1]:+.3f}). Both joint lead tests reject (4 km p={preferred['joint_lead_tests']['spatial_4000m']['p_value']:.3g}; adoption-month p={preferred['joint_lead_tests']['adoption_month']['p_value']:.3g}), and the simultaneous lead intervals exclude zero at k={','.join(str(value) for value in preferred['lead_path_summary']['months_whose_simultaneous_interval_excludes_zero'])}. The six- and twelve-month joint placebo paths reject (p={placebos[6]['joint_test_adoption_month']['p_value']:.3g} and p={placebos[12]['joint_test_adoption_month']['p_value']:.3g}), but their average pseudo-post contrasts are small and statistically compatible with zero ({placebos[6]['average_pseudo_post']['estimate']:+.3f}, p={placebos[6]['average_pseudo_post']['p_value']:.3f}; {placebos[12]['average_pseudo_post']['estimate']:+.3f}, p={placebos[12]['average_pseudo_post']['p_value']:.3f}).

## Simultaneous neighborhood establishment

Holding CEM-3 and the 25-source cohort minimum fixed, allowing same-month neighboring sources gives {paired_allowed['attrition']['treated_after_weighting_and_cohort_gate']:,} sources, a spatial joint-lead p-value of {paired_allowed['joint_lead_tests']['spatial_4000m']['p_value']:.3g}, and an average post contrast of {paired_allowed['post_average']['spatial_4000m']['estimate']:+.3f} deg C. Excluding same-month neighboring sources leaves {strict['attrition']['treated_after_weighting_and_cohort_gate']:,} sources; its spatial and adoption-month joint-lead p-values are {strict['joint_lead_tests']['spatial_4000m']['p_value']:.3f} and {strict['joint_lead_tests']['adoption_month']['p_value']:.3f}, and all simultaneous lead intervals include zero. Mean absolute lead magnitude falls from {report['same_month_establishment_sensitivity']['mean_absolute_lead_same_month_allowed']:.3f} to {report['same_month_establishment_sensitivity']['mean_absolute_lead_same_month_excluded']:.3f} deg C, a {100 * report['same_month_establishment_sensitivity']['mean_absolute_lead_attenuation_fraction']:.0f}% attenuation. Its average post contrast is {strict_average['estimate']:+.3f} deg C (4 km 95% CI {strict_average['ci95'][0]:+.3f} to {strict_average['ci95'][1]:+.3f}). Its average six- and twelve-month pseudo-post contrasts are also null ({strict_placebos[6]['average_pseudo_post']['estimate']:+.3f}, p={strict_placebos[6]['average_pseudo_post']['p_value']:.3f}; {strict_placebos[12]['average_pseudo_post']['estimate']:+.3f}, p={strict_placebos[12]['average_pseudo_post']['p_value']:.3f}). This like-for-like attenuation suggests that simultaneous neighborhood establishment may produce an important share of the preferred specification's pre-event movement. Because exclusion changes source composition, it is suggestive rather than a mechanism decomposition.

## Linear-pretrend continuation sensitivity

Continuing the GLS linear component of the preferred lead path beyond k=-1 projects an average no-event contrast of {preferred_pretrend['projected_no-event_post_average']:+.3f} deg C and leaves an adjusted average of {preferred_pretrend['adjusted_post_average']:+.3f} deg C (95% CI {preferred_pretrend['adjusted_post_ci95'][0]:+.3f} to {preferred_pretrend['adjusted_post_ci95'][1]:+.3f}). Under strict local-first, the corresponding projected contrast is {strict_pretrend['projected_no-event_post_average']:+.3f} deg C and the adjusted average is {strict_pretrend['adjusted_post_average']:+.3f} deg C (95% CI {strict_pretrend['adjusted_post_ci95'][0]:+.3f} to {strict_pretrend['adjusted_post_ci95'][1]:+.3f}). This is a sensitivity to one continuation rule, not a corrected causal estimate.

Fixed receivers also become greener around source onset: their average NDVI contrast over k=0,...,24 is {report['fixed_receiver_neighbor_ndvi']['post_average']['spatial_4000m']['estimate']:+.3f}, and its joint leads reject (p={report['fixed_receiver_neighbor_ndvi']['joint_lead_tests']['spatial_4000m']['p_value']:.3g}). The LST path therefore cannot be separated from receiver vegetation changes or shared local greening conditions.

## Geometry

The preferred sample spans {geometry['source_bbox_width_km']:.1f} km east-west and {geometry['source_bbox_height_km']:.1f} km north-south, with {geometry['treated_sources']:,} treated sources and {geometry['unique_fixed_receivers']:,} unique fixed receivers. Rings 1--3 span approximately 27--122 m on the working lattice.
"""
    )
    report["artifacts"] = {
        "figure": str(figure_path),
        "generated_tex": str(tex_path),
        "markdown": str(markdown_path),
    }


def main() -> int:
    ensure_dirs()
    started = time.time()
    meta = find_riskset_cache_meta(PHASE5E_CACHE_DIR, 0.2, 3)
    pixel_ids, ndvi, lst = load_riskset_matrices(meta)
    t0 = load_treatment_times(TREATMENT_TAG, pixel_ids)
    smooth = compute_smoothed_ndvi(ndvi, "trailing_mean", 3)
    above = (smooth > 0.2) & np.isfinite(smooth)

    all_pid, all_lon, all_lat = load_full_coordinates()
    lon_values, lat_values, grid, row_by_pid, col_by_pid = build_grid_index(all_pid, all_lon, all_lat)
    dx_m = 111_320 * math.cos(math.radians(float((lat_values.min()+lat_values.max())/2))) * float(np.median(np.diff(lon_values)))
    dy_m = 111_320 * float(np.median(np.diff(lat_values)))
    weights, presence = build_source_receiver_weights(grid, row_by_pid, col_by_pid, pixel_ids, 3, dx_m, dy_m)
    rings = {ring: ring_presence(grid, row_by_pid, col_by_pid, pixel_ids, ring) for ring in (1, 2, 3)}
    caches = outcome_caches(weights, presence, lst, ndvi, t0)

    supported_index = np.flatnonzero((t0 >= 12) & (t0 <= T_MONTHS - 25))
    prior = np.zeros(t0.size, dtype=np.uint8)
    current = np.zeros(t0.size, dtype=np.uint8)
    prior[supported_index] = caches["neighbor_treated"][supported_index, t0[supported_index]-1]
    current[supported_index] = caches["neighbor_treated"][supported_index, t0[supported_index]]
    local_first = (t0 >= 0) & (prior == 0)
    strict_local_first = local_first & (current == 0)

    risk_lon = all_lon[pixel_ids]
    risk_lat = all_lat[pixel_ids]
    tile_codes = {meters: build_tile_codes(risk_lon, risk_lat, meters) for meters in (1000, 2000, 4000)}
    specifications = [
        ("trailing_dynamic_unweighted_min50", caches["dynamic_lst"], local_first, "none", 0, 50),
        ("trailing_fixed_unweighted_min50", caches["fixed_lst"], local_first, "none", 0, 50),
        ("trailing_fixed_cem3_min50", caches["fixed_lst"], local_first, "cem", 3, 50),
        ("trailing_fixed_cem5_min50", caches["fixed_lst"], local_first, "cem", 5, 50),
        ("trailing_fixed_cem5_min25", caches["fixed_lst"], local_first, "cem", 5, 25),
        ("trailing_fixed_cem3_min25", caches["fixed_lst"], local_first, "cem", 3, 25),
        ("trailing_fixed_cem3_strict_min25", caches["fixed_lst"], strict_local_first, "cem", 3, 25),
    ]
    variants, design_by_name = [], {}
    for name, outcome, local_rule, weighting, cem_bins, min_cohort in specifications:
        result, designs = estimate(
            name, outcome, t0, local_rule, caches["neighbor_treated"], above,
            lst, ndvi, tile_codes, weighting, cem_bins, min_cohort,
        )
        variants.append(result)
        design_by_name[name] = designs
    preferred = next(item for item in variants if item["name"] == "trailing_fixed_cem3_min50")
    if "error" in preferred:
        raise RuntimeError("Preferred WP7 specification is not estimable")
    preferred_designs = design_by_name["trailing_fixed_cem3_min50"]
    neighbor_ndvi, _ = estimate(
        "trailing_fixed_neighbor_ndvi_cem3_min50", caches["fixed_ndvi"], t0, local_first,
        caches["neighbor_treated"], above, lst, ndvi, tile_codes, "cem", 3, 50,
    )
    geometry, sources, receivers = sample_geometry(
        preferred_designs, t0, rings, presence, risk_lon, risk_lat, dx_m, dy_m
    )
    submitted = json.loads(SUBMITTED_REPORT.read_text())
    paired_allowed = next(
        item for item in variants if item["name"] == "trailing_fixed_cem3_min25"
    )
    paired_strict = next(
        item for item in variants if item["name"] == "trailing_fixed_cem3_strict_min25"
    )
    lead_index = np.flatnonzero((K >= -12) & (K <= -2))
    allowed_mean_absolute_lead = float(
        np.mean(np.abs(np.asarray(paired_allowed["beta"])[lead_index]))
    )
    strict_mean_absolute_lead = float(
        np.mean(np.abs(np.asarray(paired_strict["beta"])[lead_index]))
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "work_package": "WP7",
        "status": "complete",
        "decision": {
            "causal_neighborhood_cooling_identified": False,
            "evidence_consistent_with_neighborhood_cooling": True,
            "preferred_interpretation": "suggestive but not definitive source-timed neighborhood cooling evidence",
            "joint_diagnostics_are_binary_gates": False,
            "reason": (
                "negative post-onset averages recur and strict local-first leads are compatible "
                "with zero, but retrospective timing, receiver NDVI change, and remaining local "
                "time-varying confounding prevent definitive causal attribution"
            ),
        },
        "submitted_benchmark": submitted,
        "design": {
            "source_clock": TREATMENT_TAG,
            "local_first": "no neighboring source adopted earlier; same-month co-adoption defines a local episode",
            "strict_local_first": "no neighboring source adopted earlier or in the same month",
            "dynamic_receiver": "contributes until its own sustained-run onset",
            "fixed_receiver": "never begins a trailing-three-month sustained run during the panel",
            "event_window": [-12, 24],
            "reference_month": -1,
            "inference": "source scores clustered by source pixel and 1/2/4 km blocks plus adoption-month heterogeneity",
        },
        "composition_audit": {
            "submitted_mean_receivers_kminus1": submitted["data"]["treated_used_baseline_untreated_receivers"]["mean"],
            "submitted_mean_receivers_k0": submitted["data"]["treated_used_k0_untreated_receivers"]["mean"],
            "submitted_mean_receivers_k12": submitted["data"]["treated_used_k12_untreated_receivers"]["mean"],
        },
        "variants": variants,
        "preferred_variant": preferred["name"],
        "same_month_establishment_sensitivity": {
            "comparison": "CEM-3 and 25-source cohort minimum held fixed",
            "same_month_allowed_variant": paired_allowed["name"],
            "same_month_excluded_variant": paired_strict["name"],
            "mean_absolute_lead_same_month_allowed": allowed_mean_absolute_lead,
            "mean_absolute_lead_same_month_excluded": strict_mean_absolute_lead,
            "mean_absolute_lead_attenuation_fraction": (
                1 - strict_mean_absolute_lead / allowed_mean_absolute_lead
            ),
            "interpretation": (
                "The attenuation of the pre-event path when same-month neighboring sources "
                "are excluded suggests that simultaneous neighborhood establishment may "
                "produce an important share of the preferred path's pre-event movement. "
                "Because the strict rule changes source composition, this is suggestive rather "
                "than a decomposition or mechanism estimate."
            ),
        },
        "fixed_receiver_neighbor_ndvi": neighbor_ndvi,
        "sample_geometry": geometry,
        "operator_replay_limitation": (
            "exact historical product replay is unavailable; the conditional "
            "native-support/interpolation envelope is reported separately"
        ),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    write_artifacts(report, preferred, variants, submitted, geometry, sources, receivers, risk_lon, risk_lat)
    report_path = REVISION_REPORT_DIR / "wp7_untreated_neighbor_audit.json"
    report["artifacts"]["json"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2))

    cohort_rows = []
    for row, design in enumerate(preferred_designs):
        for col, event_time in enumerate(K):
            cohort_rows.append(
                {
                    "cohort_t0": design.g,
                    "cohort": time_label(design.g),
                    "event_time": int(event_time),
                    "att": preferred["cohort_att"][row][col],
                    "treated": int(design.treated.size),
                    "controls": int(design.controls.size),
                }
            )
    write_csv(REVISION_REPORT_DIR / "wp7_untreated_neighbor_cohort_effects.csv", cohort_rows)
    print(f"Saved {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
