#!/usr/bin/env python3
"""WP5 seasonal analysis aligned exactly with the preferred sustained WP4 design.

The script reuses the preferred trailing-three-month, CEM-5 sustained-onset cohort
design and raw-LST group-time contrasts.  It aggregates post-onset ATT(g,t) cells by
the calendar season of t, keeping the WP4 two-stage weighting: matched treated-cohort
size within each event month, then equal weight across event months k=0,...,24.

In addition to absolute LST contrasts, it reports two descriptive normalizations:
  1. percent of the same-design untreated background temperature measured in Kelvin;
  2. degrees C per 0.1 of the corresponding group-time NDVI contrast.

The Kelvin normalization avoids percentage changes based on the arbitrary zero of the
Celsius scale.  The NDVI normalization is descriptive because persistence selects the
post-onset greenness path.  Neither normalization converts the result into a causal
effect or separates physical mechanisms.
"""

from __future__ import annotations

import csv
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[1] / "reports" / "cache" / "matplotlib"),
)

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

import phase5e_wp4_group_time_event_study as wp4
from phase5e_event_study_extensive import trailing_mean
from revision_paths import REPO_DIR, REVISION_REPORT_DIR


FIGS_DIR = REPO_DIR / "reports" / "Figs"
KELVIN_OFFSET = 273.15

SEASONS = {
    "winter_djf": {"label": "Winter (DJF)", "months": (12, 1, 2)},
    "summer_jja": {"label": "Summer (JJA)", "months": (6, 7, 8)},
    "hot_maysep": {"label": "Hot season (May–Sep)", "months": (5, 6, 7, 8, 9)},
}


def preferred_params() -> wp4.Params:
    return wp4.Params(
        tag="wp5_sustained_seasonal",
        treatment_times_tag="wp4b_trailing3_sustained_onset",
        estimand="sustained_onset",
        ndvi_threshold=0.2,
        min_green_months=3,
        smooth_type="trailing_mean",
        smooth_window=3,
        pre_window=12,
        pre_max_above=0,
        k_pre=12,
        k_post=24,
        min_treated_per_cohort=50,
        controls_future_treated_only=True,
        control_below="baseline_event",
        control_match_pre=True,
        control_weighting="cem",
        cem_bins=5,
        cem_features=("lst_slope", "lst_amp", "ndvi_mean", "ndvi_slope"),
        match_min_pre_obs=12,
        max_controls_per_cohort=None,
        tile_meters=(1000, 2000),
        bootstrap_reps=999,
        placebo_shifts=(6, 12),
        seed=123,
        cache_dir=str(REPO_DIR / "reports" / "cache" / "phase5e"),
        max_cohorts=None,
    )


def month_of_year(relative_t: int) -> int:
    absolute = wp4.START_TIME_IDX + int(relative_t)
    return ((absolute - 1) % 12) + 1


def season_weights(
    designs: list[wp4.CohortDesign],
    values: np.ndarray,
    k_values: np.ndarray,
    months: tuple[int, ...],
) -> tuple[np.ndarray, dict]:
    """Return two-stage cell weights for one post-onset calendar season."""
    groups, count_k = values.shape
    weights = np.zeros((groups, count_k), dtype=np.float64)
    treated_size = np.asarray([d.treated_idx.size for d in designs], dtype=np.float64)
    active_cols: list[int] = []
    cell_count = 0
    cohorts: set[int] = set()

    for col, k_value in enumerate(k_values):
        if int(k_value) < 0:
            continue
        mask = np.asarray(
            [
                month_of_year(d.cohort_t0 + int(k_value)) in months
                and np.isfinite(values[row, col])
                for row, d in enumerate(designs)
            ],
            dtype=bool,
        )
        denom = float(treated_size[mask].sum())
        if denom <= 0:
            continue
        weights[mask, col] = treated_size[mask] / denom
        active_cols.append(col)
        cell_count += int(mask.sum())
        cohorts.update(int(designs[row].cohort_t0) for row in np.where(mask)[0])

    if not active_cols:
        raise RuntimeError(f"No post-onset cells found for months {months}")
    weights[:, active_cols] /= len(active_cols)
    return weights, {
        "event_months_contributing": len(active_cols),
        "cohort_time_cells": cell_count,
        "unique_cohorts": len(cohorts),
    }


def cell_control_levels(
    designs: list[wp4.CohortDesign],
    t0_idx: np.ndarray,
    outcome: np.ndarray,
    k_values: np.ndarray,
    offset: float = 0.0,
) -> np.ndarray:
    levels = np.full((len(designs), len(k_values)), np.nan, dtype=np.float64)
    for row, design in enumerate(designs):
        t0_c = t0_idx[design.control_idx]
        for col, k_value in enumerate(k_values):
            calendar_t = design.cohort_t0 + int(k_value)
            current = outcome[design.control_idx, calendar_t].astype(np.float64, copy=False)
            eligible = (t0_c < 0) | (t0_c > calendar_t)
            mean, _, _ = wp4.safe_weighted_mean(
                current + offset,
                np.where(eligible, design.control_weights, 0.0),
            )
            levels[row, col] = mean
    return levels


def linear_cell_estimate(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(np.where(np.isfinite(values), values, 0.0) * weights))


def group_time_influence(
    designs: list[wp4.CohortDesign],
    t0_idx: np.ndarray,
    outcome: np.ndarray,
    k_values: np.ndarray,
    group_time: dict[str, np.ndarray],
    weights: np.ndarray,
    n_pixels: int,
) -> np.ndarray:
    scores = np.zeros(n_pixels, dtype=np.float64)
    mean_t = group_time["mean_treated_change"]
    mean_c = group_time["mean_control_change"]
    for row, design in enumerate(designs):
        g = design.cohort_t0
        baseline_t = outcome[design.treated_idx, g - 1].astype(np.float64, copy=False)
        baseline_c = outcome[design.control_idx, g - 1].astype(np.float64, copy=False)
        t0_c = t0_idx[design.control_idx]
        for col, k_value in enumerate(k_values):
            a = float(weights[row, col])
            if a == 0 or not np.isfinite(mean_t[row, col]) or not np.isfinite(mean_c[row, col]):
                continue
            calendar_t = g + int(k_value)
            diff_t = outcome[design.treated_idx, calendar_t].astype(np.float64, copy=False) - baseline_t
            valid_t = np.isfinite(diff_t)
            if valid_t.any():
                ids = design.treated_idx[valid_t]
                contribution = a * (diff_t[valid_t] - mean_t[row, col]) / valid_t.sum()
                np.add.at(scores, ids, contribution)

            diff_c = outcome[design.control_idx, calendar_t].astype(np.float64, copy=False) - baseline_c
            eligible = (t0_c < 0) | (t0_c > calendar_t)
            valid_c = eligible & np.isfinite(diff_c) & (design.control_weights > 0)
            if valid_c.any():
                w = design.control_weights[valid_c]
                ids = design.control_idx[valid_c]
                contribution = -a * (w / w.sum()) * (diff_c[valid_c] - mean_c[row, col])
                np.add.at(scores, ids, contribution)
    return scores


def control_level_influence(
    designs: list[wp4.CohortDesign],
    t0_idx: np.ndarray,
    outcome: np.ndarray,
    k_values: np.ndarray,
    cell_means: np.ndarray,
    weights: np.ndarray,
    n_pixels: int,
    offset: float = 0.0,
) -> np.ndarray:
    scores = np.zeros(n_pixels, dtype=np.float64)
    for row, design in enumerate(designs):
        t0_c = t0_idx[design.control_idx]
        for col, k_value in enumerate(k_values):
            a = float(weights[row, col])
            if a == 0 or not np.isfinite(cell_means[row, col]):
                continue
            calendar_t = design.cohort_t0 + int(k_value)
            current = outcome[design.control_idx, calendar_t].astype(np.float64, copy=False) + offset
            eligible = (t0_c < 0) | (t0_c > calendar_t)
            valid = eligible & np.isfinite(current) & (design.control_weights > 0)
            if valid.any():
                w = design.control_weights[valid]
                ids = design.control_idx[valid]
                contribution = a * (w / w.sum()) * (current[valid] - cell_means[row, col])
                np.add.at(scores, ids, contribution)
    return scores


def cohort_cell_scores(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Cohort heterogeneity scores, centered within each event month."""
    groups, count_k = values.shape
    output = np.zeros(groups, dtype=np.float64)
    for col in range(count_k):
        w = weights[:, col]
        total = float(w.sum())
        if total <= 0:
            continue
        beta_k = float(np.sum(w * np.where(np.isfinite(values[:, col]), values[:, col], 0.0)) / total)
        output += w * np.where(np.isfinite(values[:, col]), values[:, col] - beta_k, 0.0)
    return output


def delta_ratio_scores(
    numerator: float,
    denominator: float,
    numerator_scores: np.ndarray,
    denominator_scores: np.ndarray,
    scale: float,
) -> np.ndarray:
    if not np.isfinite(denominator) or abs(denominator) < 1e-8:
        return np.full_like(numerator_scores, np.nan, dtype=np.float64)
    return (
        scale / denominator * numerator_scores
        - scale * numerator / (denominator * denominator) * denominator_scores
    )


def cluster_se(scores: np.ndarray, cluster_code: np.ndarray | None = None) -> tuple[float, int]:
    if cluster_code is None:
        active = scores[np.isfinite(scores) & (scores != 0)]
        groups = int(active.size)
        if groups == 0:
            return math.nan, 0
        variance = float(active @ active)
    else:
        finite = np.isfinite(scores)
        collapsed = np.bincount(
            cluster_code[finite], weights=scores[finite], minlength=int(cluster_code.max()) + 1
        )
        collapsed = collapsed[collapsed != 0]
        groups = int(collapsed.size)
        if groups == 0:
            return math.nan, 0
        variance = float(collapsed @ collapsed)
    if groups > 1:
        variance *= groups / (groups - 1.0)
    return math.sqrt(max(variance, 0.0)), groups


def inference_triplet(
    hot_value: float,
    winter_value: float,
    hot_pixel: np.ndarray,
    winter_pixel: np.ndarray,
    hot_cohort: np.ndarray,
    winter_cohort: np.ndarray,
    tile_codes: dict[int, np.ndarray],
) -> dict:
    values = {
        "winter": winter_value,
        "hot": hot_value,
        "hot_minus_winter": hot_value - winter_value,
    }
    pixel_scores = {
        "winter": winter_pixel,
        "hot": hot_pixel,
        "hot_minus_winter": hot_pixel - winter_pixel,
    }
    cohort_scores = {
        "winter": winter_cohort,
        "hot": hot_cohort,
        "hot_minus_winter": hot_cohort - winter_cohort,
    }
    output: dict[str, dict] = {}
    for key, estimate in values.items():
        se_pixel, n_pixel = cluster_se(pixel_scores[key])
        spatial: dict[str, dict] = {}
        for meters, code in tile_codes.items():
            se, groups = cluster_se(pixel_scores[key], code)
            spatial[f"{meters}m"] = {"se": se, "clusters": groups}
        se_cohort, n_cohort = cluster_se(cohort_scores[key])
        se_conservative = max(spatial["2000m"]["se"], se_cohort)
        z = estimate / se_conservative if se_conservative > 0 else math.nan
        output[key] = {
            "estimate": estimate,
            "se_pixel": se_pixel,
            "pixel_clusters": n_pixel,
            "spatial": spatial,
            "se_cohort": se_cohort,
            "cohort_clusters": n_cohort,
            "se_conservative": se_conservative,
            "ci95": [estimate - 1.96 * se_conservative, estimate + 1.96 * se_conservative],
            "z": z,
            "p_value": float(2 * norm.sf(abs(z))) if np.isfinite(z) else None,
        }
    return output


def season_components(
    season_key: str,
    designs: list[wp4.CohortDesign],
    t0_idx: np.ndarray,
    lst: np.ndarray,
    ndvi: np.ndarray,
    k_values: np.ndarray,
    gt_lst: dict[str, np.ndarray],
    gt_ndvi: dict[str, np.ndarray],
    control_kelvin: np.ndarray,
    n_pixels: int,
) -> dict:
    meta = SEASONS[season_key]
    weights, support = season_weights(designs, gt_lst["att"], k_values, meta["months"])
    lst_att = linear_cell_estimate(gt_lst["att"], weights)
    ndvi_att = linear_cell_estimate(gt_ndvi["att"], weights)
    background_kelvin = linear_cell_estimate(control_kelvin, weights)

    lst_pixel = group_time_influence(
        designs, t0_idx, lst, k_values, gt_lst, weights, n_pixels
    )
    ndvi_pixel = group_time_influence(
        designs, t0_idx, ndvi, k_values, gt_ndvi, weights, n_pixels
    )
    background_pixel = control_level_influence(
        designs,
        t0_idx,
        lst,
        k_values,
        control_kelvin,
        weights,
        n_pixels,
        offset=KELVIN_OFFSET,
    )

    lst_cohort = cohort_cell_scores(gt_lst["att"], weights)
    ndvi_cohort = cohort_cell_scores(gt_ndvi["att"], weights)
    background_cohort = cohort_cell_scores(control_kelvin, weights)

    kelvin_percent = 100.0 * lst_att / background_kelvin
    per_01_ndvi = 0.1 * lst_att / ndvi_att
    return {
        "season_key": season_key,
        "label": meta["label"],
        "months": list(meta["months"]),
        "support": support,
        "weights": weights,
        "values": {
            "lst_c": lst_att,
            "ndvi": ndvi_att,
            "background_kelvin": background_kelvin,
            "background_celsius": background_kelvin - KELVIN_OFFSET,
            "kelvin_percent": kelvin_percent,
            "lst_per_0_1_ndvi": per_01_ndvi,
        },
        "pixel_scores": {
            "lst_c": lst_pixel,
            "ndvi": ndvi_pixel,
            "background_kelvin": background_pixel,
            "kelvin_percent": delta_ratio_scores(
                lst_att, background_kelvin, lst_pixel, background_pixel, 100.0
            ),
            "lst_per_0_1_ndvi": delta_ratio_scores(
                lst_att, ndvi_att, lst_pixel, ndvi_pixel, 0.1
            ),
        },
        "cohort_scores": {
            "lst_c": lst_cohort,
            "ndvi": ndvi_cohort,
            "background_kelvin": background_cohort,
            "kelvin_percent": delta_ratio_scores(
                lst_att, background_kelvin, lst_cohort, background_cohort, 100.0
            ),
            "lst_per_0_1_ndvi": delta_ratio_scores(
                lst_att, ndvi_att, lst_cohort, ndvi_cohort, 0.1
            ),
        },
    }


def comparison(
    hot: dict, winter: dict, tile_codes: dict[int, np.ndarray]
) -> dict:
    output = {
        "hot_season": hot["season_key"],
        "winter_season": winter["season_key"],
        "hot_support": hot["support"],
        "winter_support": winter["support"],
        "metrics": {},
    }
    for key, unit in [
        ("lst_c", "degrees Celsius"),
        ("kelvin_percent", "percent of untreated background temperature in Kelvin"),
        ("ndvi", "NDVI units"),
        ("lst_per_0_1_ndvi", "degrees Celsius per 0.1 NDVI contrast"),
    ]:
        result = inference_triplet(
            hot["values"][key],
            winter["values"][key],
            hot["pixel_scores"][key],
            winter["pixel_scores"][key],
            hot["cohort_scores"][key],
            winter["cohort_scores"][key],
            tile_codes,
        )
        output["metrics"][key] = {"unit": unit, **result}
    output["background_temperature"] = {
        "winter_celsius": winter["values"]["background_celsius"],
        "hot_celsius": hot["values"]["background_celsius"],
    }
    return output


def write_csv_rows(path: Path, comparisons: dict[str, dict]) -> None:
    rows: list[dict] = []
    for comparison_key, comp in comparisons.items():
        for metric, values in comp["metrics"].items():
            for contrast in ["winter", "hot", "hot_minus_winter"]:
                item = values[contrast]
                rows.append(
                    {
                        "comparison": comparison_key,
                        "metric": metric,
                        "unit": values["unit"],
                        "contrast": contrast,
                        "estimate": item["estimate"],
                        "se_pixel": item["se_pixel"],
                        "se_spatial_1000m": item["spatial"]["1000m"]["se"],
                        "se_spatial_2000m": item["spatial"]["2000m"]["se"],
                        "se_cohort": item["se_cohort"],
                        "se_conservative": item["se_conservative"],
                        "ci95_lower": item["ci95"][0],
                        "ci95_upper": item["ci95"][1],
                        "p_value": item["p_value"],
                    }
                )
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(comparisons: dict[str, dict], path: Path) -> None:
    winter = comparisons["jja_vs_djf"]
    hot = comparisons["maysep_vs_djf"]
    order = [
        ("Winter (DJF)", winter, "winter", "#377eb8"),
        ("Summer (JJA)", winter, "hot", "#e66101"),
        ("Hot season (May–Sep)", hot, "hot", "#b35806"),
    ]
    panels = [
        ("lst_c", "Raw-LST contrast (°C)", "A. Absolute contrast"),
        ("kelvin_percent", "Percent of untreated background (K)", "B. Background-scaled"),
        ("lst_per_0_1_ndvi", "°C per 0.1 NDVI contrast", "C. Vegetation-condition normalized"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    for ax, (metric, ylabel, title) in zip(axes, panels):
        x = np.arange(len(order))
        values = np.asarray([comp["metrics"][metric][which]["estimate"] for _, comp, which, _ in order])
        errors = np.asarray([1.96 * comp["metrics"][metric][which]["se_conservative"] for _, comp, which, _ in order])
        colors = [color for _, _, _, color in order]
        ax.errorbar(x, values, yerr=errors, fmt="none", ecolor=colors[0], alpha=0)
        for position, value, error, color in zip(x, values, errors, colors):
            ax.errorbar(position, value, yerr=error, fmt="o", color=color, capsize=4, markersize=6)
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.set_xticks(x, [label for label, _, _, _ in order], rotation=18, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title, weight="bold", fontsize=10.5)
        ax.grid(axis="y", color="#dddddd", linewidth=0.55)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Seasonal sustained-greening contrasts under the preferred design",
        fontsize=13,
        weight="bold",
    )
    fig.text(
        0.5,
        -0.02,
        "Bars use max(2 km spatial-block, onset-cohort) 95% intervals. All quantities are descriptive.",
        ha="center",
        fontsize=8.5,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    params = preferred_params()
    REVISION_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    print("[WP5] Seasonal group-time analysis aligned with preferred sustained WP4")
    meta = wp4.find_riskset_cache_meta(
        Path(params.cache_dir), params.ndvi_threshold, params.min_green_months
    )
    pixel_ids, ndvi, lst = wp4.load_riskset(meta)
    t0_idx = wp4.load_treatment_times(params.treatment_times_tag, pixel_ids)
    ndvi_smoothed = trailing_mean(ndvi, params.smooth_window)
    above = (ndvi_smoothed > params.ndvi_threshold) & np.isfinite(ndvi_smoothed)
    del ndvi_smoothed

    cohorts = wp4.supported_cohorts(t0_idx, params)
    designs = wp4.build_designs(
        cohorts,
        t0_idx,
        above,
        ndvi,
        lst,
        params,
        np.random.default_rng(params.seed),
    )
    if len(designs) != 22:
        raise RuntimeError(f"Expected 22 preferred WP4 cohorts, found {len(designs)}")

    treated = np.unique(np.concatenate([d.treated_idx for d in designs]))
    controls = np.unique(np.concatenate([d.control_idx for d in designs]))
    if treated.size != 2290 or controls.size != 8326:
        raise RuntimeError(
            f"Preferred WP4 sample mismatch: treated={treated.size}, controls={controls.size}"
        )

    k_values = np.asarray(
        [k for k in range(-params.k_pre, params.k_post + 1) if k != -1], dtype=np.int32
    )
    print("Estimating raw-LST and raw-NDVI group-time cells...")
    gt_lst = wp4.estimate_group_time(designs, t0_idx, lst, k_values)
    gt_ndvi = wp4.estimate_group_time(designs, t0_idx, ndvi, k_values)
    control_kelvin = cell_control_levels(
        designs, t0_idx, lst, k_values, offset=KELVIN_OFFSET
    )

    print("Building 1 km and 2 km spatial clusters...")
    lon, lat = wp4.load_risk_coordinates(pixel_ids)
    tile_codes = {
        meters: wp4.build_tile_codes(lon, lat, meters) for meters in params.tile_meters
    }
    del lon, lat

    components = {
        key: season_components(
            key,
            designs,
            t0_idx,
            lst,
            ndvi,
            k_values,
            gt_lst,
            gt_ndvi,
            control_kelvin,
            pixel_ids.size,
        )
        for key in SEASONS
    }
    comparisons = {
        "jja_vs_djf": comparison(
            components["summer_jja"], components["winter_djf"], tile_codes
        ),
        "maysep_vs_djf": comparison(
            components["hot_maysep"], components["winter_djf"], tile_codes
        ),
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "work_package": 5,
        "design": {
            "inherits_wp4_tag": "wp4b_sustained_trailing3_cem5_min50_obs12",
            "estimand": "retrospectively confirmed sustained-run onset",
            "interpretation": "descriptive successful-establishment trajectory",
            "outcome": "raw daytime land-surface temperature",
            "aggregation": (
                "matched-treated-size weights across cohorts within each event month, "
                "then equal weight over k=0,...,24 within each calendar season"
            ),
            "season_definitions": {
                key: {"label": value["label"], "months": list(value["months"])}
                for key, value in SEASONS.items()
            },
            "normalizations": {
                "kelvin_percent": (
                    "100 times the seasonal raw-LST contrast divided by the same-design "
                    "not-yet-onset control mean in Kelvin; descriptive, not thermodynamic efficacy"
                ),
                "lst_per_0_1_ndvi": (
                    "seasonal LST contrast divided by the corresponding raw-NDVI group-time "
                    "contrast and scaled to 0.1 NDVI; descriptive because persistence selects NDVI"
                ),
            },
            "inference": (
                "pixel, 1 km, 2 km spatial-block, and onset-cohort influence covariance; "
                "reported pointwise SE is max(2 km, onset cohort)"
            ),
        },
        "sample": {
            "risk_set_pixels": int(pixel_ids.size),
            "cohorts": len(designs),
            "unique_treated_pixels": int(treated.size),
            "stacked_treated_pixels": int(sum(d.treated_idx.size for d in designs)),
            "unique_control_pixels": int(controls.size),
            "stacked_control_pixels": int(sum(d.control_idx.size for d in designs)),
            "treated_control_overlap": int(np.intersect1d(treated, controls).size),
            "control_sampling": "none; all CEM-supported controls retained",
        },
        "comparisons": comparisons,
        "limitations": [
            "Sustained-run membership is determined retrospectively from the following 11 months.",
            "Lead and placebo diagnostics for the underlying WP4 path reject.",
            "Seasonal retrieval, atmospheric, and sun-angle differences cannot be separated without product-level provenance or external validation.",
            "The NDVI normalization is selected by the treatment definition and does not identify a physiological response curve.",
        ],
    }

    report_path = REVISION_REPORT_DIR / "wp5_seasonal_group_time.json"
    csv_path = REVISION_REPORT_DIR / "wp5_seasonal_group_time.csv"
    figure_path = FIGS_DIR / "wp5_seasonal_group_time.png"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    write_csv_rows(csv_path, comparisons)
    plot_results(comparisons, figure_path)
    print(f"Saved {report_path}")
    print(f"Saved {csv_path}")
    print(f"Saved {figure_path}")


if __name__ == "__main__":
    main()
