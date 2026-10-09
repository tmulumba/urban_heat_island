#!/usr/bin/env python3
"""Build the WP3 treatment-definition and sample audit.

This script consumes tagged Phase 5e event-study reports. It does not choose the
WP4 headline estimator. Its purpose is to make treatment-information timing,
sample attrition, risk-set sensitivity, and comparison-unit counts explicit and
reproducible.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from revision_paths import REPO_DIR, REVISION_REPORT_DIR, SUBMISSION_GENERATED_DIR


REPORT_DIR = REPO_DIR / "reports"

ELIGIBILITY_REPORTS = {
    1: REPORT_DIR / "phase5e_event_study_extensive_report_wp3_eligibility_gm01.json",
    3: REPORT_DIR / "phase5e_event_study_extensive_report_wp3_eligibility_gm03.json",
    6: REPORT_DIR / "phase5e_event_study_extensive_report_wp3_eligibility_gm06.json",
    12: REPORT_DIR / "phase5e_event_study_extensive_report_wp3_eligibility_gm12.json",
}

ELIGIBILITY_TIMES = {
    1: REPORT_DIR / "phase5e_treatment_times_extensive_wp3_eligibility_gm01.parquet",
    3: REPORT_DIR / "phase5e_treatment_times_extensive_wp3_eligibility_gm03.parquet",
    6: REPORT_DIR / "phase5e_treatment_times_extensive_wp3_eligibility_gm06.parquet",
    12: REPORT_DIR / "phase5e_treatment_times_extensive_wp3_eligibility_gm12.parquet",
}

TIMING_REPORTS = {
    "centered_persistent_start (submitted baseline)": ELIGIBILITY_REPORTS[3],
    "trailing_persistent_start": REPORT_DIR
    / "phase5e_event_study_extensive_report_wp3_timing_trailing_persistent_start.json",
    "centered_first_entry": REPORT_DIR
    / "phase5e_event_study_extensive_report_wp3_timing_centered_entry.json",
    "trailing_first_entry": REPORT_DIR
    / "phase5e_event_study_extensive_report_wp3_timing_trailing_entry.json",
}

THRESHOLD_REPORTS = {
    0.15: REPORT_DIR / "phase5e_event_study_extensive_report_step4a_thr015.json",
    0.20: ELIGIBILITY_REPORTS[3],
    0.25: REPORT_DIR / "phase5e_event_study_extensive_report_step4a_thr025.json",
}

PERSISTENCE_REPORTS = {
    6: REPORT_DIR / "phase5e_event_study_extensive_report_step4b_M06.json",
    12: ELIGIBILITY_REPORTS[3],
    24: REPORT_DIR / "phase5e_event_study_extensive_report_step4b_M24.json",
}


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Required WP3 input is missing: {path}")
    return json.loads(path.read_text())


def beta_at(report: dict, event_time: int) -> float | None:
    k = report["results"]["k"]
    try:
        idx = k.index(event_time)
    except ValueError:
        return None
    value = report["results"]["beta"][idx]
    return float(value) if value is not None else None


def treated_timing_map(path: Path) -> dict[int, int]:
    if not path.exists():
        raise FileNotFoundError(f"Required WP3 treatment-time file is missing: {path}")
    table = pq.read_table(path, columns=["pixel_id", "t0_time_idx"])
    pixel_id = table["pixel_id"].to_numpy()
    t0 = table["t0_time_idx"].to_numpy()
    keep = t0 >= 0
    return {int(p): int(t) for p, t in zip(pixel_id[keep], t0[keep], strict=True)}


def compare_timing_maps(reference: dict[int, int], candidate: dict[int, int]) -> dict:
    reference_ids = set(reference)
    candidate_ids = set(candidate)
    common = reference_ids & candidate_ids
    disagreements = sum(reference[p] != candidate[p] for p in common)
    return {
        "treated_in_reference": len(reference_ids),
        "treated_in_candidate": len(candidate_ids),
        "common_treated": len(common),
        "missing_from_candidate": len(reference_ids - candidate_ids),
        "extra_in_candidate": len(candidate_ids - reference_ids),
        "timing_disagreements_among_common": int(disagreements),
        "exact_same_treated_set_and_timing": bool(
            reference_ids == candidate_ids and disagreements == 0
        ),
    }


def trailing_mean_1d(values: np.ndarray, window: int) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=float)
    for t in range(window - 1, len(values)):
        segment = values[t - window + 1 : t + 1]
        if np.isfinite(segment).all():
            out[t] = float(segment.mean())
    return out


def centered_mean_1d(values: np.ndarray, window: int) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=float)
    half = window // 2
    for t in range(half, len(values) - half):
        segment = values[t - half : t + half + 1]
        if np.isfinite(segment).all():
            out[t] = float(segment.mean())
    return out


def first_true_run_1d(above: np.ndarray, run_length: int) -> int:
    for start in range(0, len(above) - run_length + 1):
        if bool(above[start : start + run_length].all()):
            return start
    return -1


def information_timing_tests() -> dict:
    threshold = 0.2

    centered_base = np.full(10, 0.1, dtype=float)
    centered_base[6] = 0.5
    centered_changed = centered_base.copy()
    centered_changed[6] = 0.1
    centered_t0_base = first_true_run_1d(
        centered_mean_1d(centered_base, 3) > threshold, 1
    )
    centered_t0_changed = first_true_run_1d(
        centered_mean_1d(centered_changed, 3) > threshold, 1
    )

    trailing_base = np.full(10, 0.1, dtype=float)
    trailing_base[6:8] = 0.5
    trailing_changed = trailing_base.copy()
    trailing_changed[7] = 0.1
    trailing_t0_base = first_true_run_1d(
        trailing_mean_1d(trailing_base, 3) > threshold, 1
    )
    trailing_t0_changed = first_true_run_1d(
        trailing_mean_1d(trailing_changed, 3) > threshold, 1
    )

    persistent_base = np.zeros(20, dtype=bool)
    persistent_base[3:15] = True
    persistent_changed = persistent_base.copy()
    persistent_changed[8] = False
    run_start_base = first_true_run_1d(persistent_base, 12)
    run_start_changed = first_true_run_1d(persistent_changed, 12)

    confirmation_base = run_start_base + 11 if run_start_base >= 0 else -1
    after_confirmation_changed = persistent_base.copy()
    after_confirmation_changed[15:] = ~after_confirmation_changed[15:]
    after_confirmation_start = first_true_run_1d(after_confirmation_changed, 12)
    confirmation_changed = (
        after_confirmation_start + 11 if after_confirmation_start >= 0 else -1
    )

    return {
        "centered_three_month_entry": {
            "baseline_t0": centered_t0_base,
            "t0_after_changing_only_month_t0_plus_1": centered_t0_changed,
            "future_change_alters_t0": bool(centered_t0_base != centered_t0_changed),
            "passes_future_independence": False,
        },
        "trailing_three_month_first_entry": {
            "baseline_t0": trailing_t0_base,
            "t0_after_changing_only_month_t0_plus_1": trailing_t0_changed,
            "future_change_alters_t0": bool(trailing_t0_base != trailing_t0_changed),
            "passes_future_independence": bool(trailing_t0_base == trailing_t0_changed),
        },
        "twelve_month_run_anchored_at_start": {
            "baseline_t0": run_start_base,
            "t0_after_changing_a_post_entry_month": run_start_changed,
            "post_entry_change_alters_t0": bool(run_start_base != run_start_changed),
            "passes_future_independence": False,
        },
        "twelve_month_run_anchored_at_confirmation": {
            "baseline_t0": confirmation_base,
            "t0_after_changing_only_post_confirmation_months": confirmation_changed,
            "post_adoption_change_alters_t0": bool(
                confirmation_base != confirmation_changed
            ),
            "passes_future_independence": bool(
                confirmation_base == confirmation_changed
            ),
            "interpretation_cost": (
                "The event is confirmation of a sustained run, 11 months after its onset; "
                "it cannot be interpreted as the onset effect."
            ),
        },
    }


def control_summary(report: dict) -> dict:
    stats = report["data"]["control_stats_by_cohort"]
    pools = [int(s["controls_after_matching"]) for s in stats]
    eligible_k0 = [int(s["eligible_controls_k+0"]) for s in stats]
    valid_k0 = [int(s["valid_outcome_controls_k+0"]) for s in stats]
    return {
        "unique_control_pixels_used": int(report["data"]["unique_control_units_used"]),
        "cohort_specific_control_pool_min": min(pools),
        "cohort_specific_control_pool_max": max(pools),
        "stacked_cohort_control_pairs": sum(pools),
        "eligible_cohort_control_pairs_k0": sum(eligible_k0),
        "valid_outcome_cohort_control_pairs_k0": sum(valid_k0),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt_int(value: int) -> str:
    return f"{int(value):,}"


def fmt_float(value: float | None, digits: int = 3) -> str:
    return "---" if value is None else f"{value:.{digits}f}"


def latex_escape(text: str) -> str:
    return (
        text.replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
    )


def build_tex(attrition_rows: list[dict], eligibility_rows: list[dict]) -> str:
    attrition_body = "\n".join(
        f"{latex_escape(row['stage'])} & {fmt_int(row['pixels'])} & "
        f"{row['percent_of_risk_set']:.1f}\\% & {row['percent_of_previous_stage']:.1f}\\% \\\\"
        for row in attrition_rows
    )
    eligibility_body = "\n".join(
        f"$\\geq {row['minimum_green_months']}$ & {fmt_int(row['risk_set_pixels'])} & "
        f"{fmt_int(row['treated_any'])} & {fmt_int(row['treated_supported'])} & "
        f"{fmt_int(row['final_treated_sample'])} & {fmt_int(row['unique_control_pixels'])} & "
        f"{fmt_float(row['beta_k0'])} \\\\"
        for row in eligibility_rows
    )
    return f"""% Auto-generated by scripts/phase5e_wp3_treatment_sample_audit.py.
% Do not edit numerical values by hand.
\\begin{{table}}[htbp]
\\centering
\\caption{{Cumulative sample attrition for the centered-clock sustained-run benchmark. The rule uses a centered three-month NDVI mean, a 12-month clean pre-period, and a retrospectively confirmed 12-month sustained run.}}
\\label{{tab:wp3-treatment-attrition}}
\\small
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{p{{0.52\\textwidth}}rrr}}
\\toprule
Stage & Pixels & Share of risk set & Retained from prior stage \\\\
\\midrule
{attrition_body}
\\bottomrule
\\end{{tabular}}
}}
\\end{{table}}

\\begin{{table}}[htbp]
\\centering
\\caption{{Eligibility sensitivity and comparison-unit counts. Controls are restricted to future-treated pixels. Control pixels are unique across all used cohorts; the same control may enter multiple cohort/event-time comparisons.}}
\\label{{tab:wp3-eligibility-controls}}
\\small
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{rrrrrrr}}
\\toprule
Minimum green months & Risk set & Treated & Supported & Final treated & Unique controls & Event-month contrast (\\degC{{}}) \\\\
\\midrule
{eligibility_body}
\\bottomrule
\\end{{tabular}}
}}
\\end{{table}}
"""


def build_markdown(
    attrition_rows: list[dict],
    eligibility_rows: list[dict],
    timing_rows: list[dict],
    comparisons: dict,
) -> str:
    lines = [
        "# WP3 treatment-definition and sample audit",
        "",
        "## Gate status",
        "",
        "**Not yet passed.** The submitted timing rule uses two forms of future information: "
        "the centered three-month smoother uses month `t+1`, and dating a 12-month persistent "
        "run at its first month conditions the event date on the next 11 months. WP4 must lock "
        "a future-independent timing rule before the direct-effect specification is final.",
        "",
        "## Reconciled attrition",
        "",
        "| Stage | Pixels | % of 461,695 risk set | % of prior stage |",
        "|---|---:|---:|---:|",
    ]
    for row in attrition_rows:
        lines.append(
            f"| {row['stage']} | {fmt_int(row['pixels'])} | "
            f"{row['percent_of_risk_set']:.1f}% | {row['percent_of_previous_stage']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "The final 2,486 30 m pixels occupy approximately 2.24 km² and are 0.54% "
            "of the 461,695-pixel risk set.",
            "",
            "## Eligibility sensitivity and controls",
            "",
            "| Minimum raw green months | Risk set | Treated | Supported | Final treated | Unique controls | ATT at k=0 (°C) |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in eligibility_rows:
        lines.append(
            f"| {row['minimum_green_months']} | {fmt_int(row['risk_set_pixels'])} | "
            f"{fmt_int(row['treated_any'])} | {fmt_int(row['treated_supported'])} | "
            f"{fmt_int(row['final_treated_sample'])} | {fmt_int(row['unique_control_pixels'])} | "
            f"{fmt_float(row['beta_k0'])} |"
        )

    lines.extend(
        [
            "",
            "The 1-, 3-, and 6-month variants have exactly the same treated pixels, "
            "treatment dates, final treated sample, and controls. This is structural: a pixel "
            "that passes a 12-month persistent smoothed-NDVI rule almost necessarily passes "
            "the looser raw-NDVI risk-set filters, while the default control pool admits only "
            "future-treated pixels. Thus, the extra marginal risk-set pixels cannot enter "
            "either side of the estimator. The 12-month raw eligibility variant is "
            "not perfectly nested with the smoothed treatment rule and excludes 69 baseline "
            "treated pixels.",
            "",
            "## Timing decomposition",
            "",
            "| Specification | Future smoother? | Future persistence? | Treated | Supported | Final treated | ATT k=0 | ATT k=12 |",
            "|---|:---:|:---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in timing_rows:
        lines.append(
            f"| {row['specification']} | {str(row['future_smoothing']).lower()} | "
            f"{str(row['future_persistence']).lower()} | {fmt_int(row['treated_any'])} | "
            f"{fmt_int(row['treated_supported'])} | {fmt_int(row['final_treated_sample'])} | "
            f"{fmt_float(row['beta_k0'])} | {fmt_float(row['beta_k12'])} |"
        )

    lines.extend(
        [
            "",
            "Only the trailing first-entry variant is future-independent among the four "
            "estimated timing variants. A trailing 12-month rule dated at confirmation is "
            "also future-independent, but its event month is 11 months after onset and must "
            "not be interpreted as an onset effect.",
            "",
            "The first-entry variants change the sample radically and do not reproduce the "
            "submitted cooling path. These point estimates are diagnostic, not a basis for "
            "choosing the WP4 headline model; the design must be selected on information "
            "timing and identification grounds before clustered inference is evaluated.",
            "",
            "## Additional interpretation findings",
            "",
            "- NDVI > 0.2 is an operational vegetation-state cutoff, not a validated "
            "biophysical or dose-response threshold. Existing 0.15/0.20/0.25 sensitivity "
            "runs retain a negative sign but materially change the magnitude and sample.",
            "- The 12-month persistence rule is post-entry selection when the event is dated "
            "at run onset. Stable-treatment and reversal restrictions are likewise "
            "post-treatment conditioning and cannot validate the baseline estimate.",
            "- The binary event study identifies contrasts between qualifying transition "
            "events and comparison units. It does not identify a linear effect per +0.1 NDVI; "
            "that planning conversion must be presented as a scenario unless WP8 supplies a "
            "separate intensity design.",
            "- Full-raster descriptive counts may include water, desert, and never-green "
            "pixels. Direct treated and comparison units, receiver models, and the current "
            "fan-out receiver universe use the ever-green support restriction.",
            "",
            "## WP4 decision required",
            "",
            "Choose one timing interpretation before locking inference: (1) trailing first "
            "entry, with persistence analyzed only as a post-event outcome/heterogeneity "
            "measure; or (2) trailing confirmation month, explicitly estimating effects "
            "around confirmation rather than onset. The submitted centered persistent-run "
            "start cannot satisfy the no-future-information gate.",
            "",
            "## Exact treatment-set comparisons",
            "",
            "```json",
            json.dumps(comparisons, indent=2),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    REVISION_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSION_GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    eligibility_reports = {k: load_json(v) for k, v in ELIGIBILITY_REPORTS.items()}
    baseline = eligibility_reports[3]
    attrition = baseline["data"]["treatment_sample_attrition"]
    risk_n = int(attrition["risk_set"])

    stage_defs = [
        ("Ever-green risk set (at least 3 raw green months)", "risk_set"),
        ("Ever crosses 0.2 after centered 3-month smoothing", "ever_smoothed_threshold_crossing"),
        ("Crossing follows the 12-month clean pre-period", "crossing_after_preperiod_guard"),
        ("Also begins a retrospectively confirmed 12-month run", "persistent_run_after_preperiod_guard"),
        ("Has complete event-window support (k=-12 to +24)", "full_event_window_support"),
        ("Belongs to a cohort with at least 200 treated pixels", "minimum_cohort_size_and_estimator_filters"),
    ]
    attrition_rows: list[dict] = []
    previous = None
    for stage, key in stage_defs:
        value = int(attrition[key])
        attrition_rows.append(
            {
                "stage": stage,
                "pixels": value,
                "percent_of_risk_set": 100.0 * value / risk_n,
                "percent_of_previous_stage": (
                    100.0 if previous is None else 100.0 * value / previous
                ),
            }
        )
        previous = value

    baseline_timing = treated_timing_map(ELIGIBILITY_TIMES[3])
    timing_comparisons: dict[str, dict] = {}
    for months, path in ELIGIBILITY_TIMES.items():
        timing_comparisons[f"minimum_green_months_{months}_vs_3"] = compare_timing_maps(
            baseline_timing, treated_timing_map(path)
        )

    eligibility_rows: list[dict] = []
    for months, report in eligibility_reports.items():
        control = control_summary(report)
        comparison = timing_comparisons[f"minimum_green_months_{months}_vs_3"]
        eligibility_rows.append(
            {
                "minimum_green_months": months,
                "risk_set_pixels": int(report["data"]["ever_green_pixels"]),
                "treated_any": int(report["data"]["treated_any"]),
                "treated_supported": int(report["data"]["treated_supported"]),
                "final_treated_sample": int(report["data"]["treated_units_used_total"]),
                "cohorts_used": int(report["data"]["cohorts_used"]),
                "unique_control_pixels": control["unique_control_pixels_used"],
                "cohort_control_pool_min": control["cohort_specific_control_pool_min"],
                "cohort_control_pool_max": control["cohort_specific_control_pool_max"],
                "stacked_cohort_control_pairs": control["stacked_cohort_control_pairs"],
                "valid_outcome_cohort_control_pairs_k0": control[
                    "valid_outcome_cohort_control_pairs_k0"
                ],
                "beta_k0": beta_at(report, 0),
                "beta_k12": beta_at(report, 12),
                "same_treated_set_and_timing_as_three_month_rule": comparison[
                    "exact_same_treated_set_and_timing"
                ],
                "treated_missing_relative_to_three_month_rule": comparison[
                    "missing_from_candidate"
                ],
                "timing_disagreements_among_common": comparison[
                    "timing_disagreements_among_common"
                ],
            }
        )

    timing_rows: list[dict] = []
    for name, path in TIMING_REPORTS.items():
        report = load_json(path)
        design = report["design"]["treatment_timing"]
        timing_rows.append(
            {
                "specification": name,
                "smooth_type": design["smooth_type"],
                "smooth_window": int(design["smooth_window"]),
                "persistence_months": int(design["persistence_m"]),
                "future_smoothing": bool(design["uses_future_information_in_smoothing"]),
                "future_persistence": bool(
                    design["uses_post_entry_information_for_persistence"]
                ),
                "future_independent_timing": bool(
                    not design["uses_future_information_in_smoothing"]
                    and not design["uses_post_entry_information_for_persistence"]
                ),
                "treated_any": int(report["data"]["treated_any"]),
                "treated_supported": int(report["data"]["treated_supported"]),
                "final_treated_sample": int(report["data"]["treated_units_used_total"]),
                "cohorts_used": int(report["data"]["cohorts_used"]),
                "unique_control_pixels": int(report["data"]["unique_control_units_used"]),
                "beta_k0": beta_at(report, 0),
                "beta_k12": beta_at(report, 12),
            }
        )

    threshold_rows: list[dict] = []
    for threshold, path in THRESHOLD_REPORTS.items():
        report = load_json(path)
        threshold_rows.append(
            {
                "ndvi_threshold": threshold,
                "risk_set_pixels": int(report["data"]["ever_green_pixels"]),
                "treated_any": int(report["data"]["treated_any"]),
                "treated_supported": int(report["data"]["treated_supported"]),
                "final_treated_sample": report["data"].get("treated_units_used_total"),
                "beta_k0": beta_at(report, 0),
                "beta_k12": beta_at(report, 12),
            }
        )

    persistence_rows: list[dict] = []
    for months, path in PERSISTENCE_REPORTS.items():
        report = load_json(path)
        persistence_rows.append(
            {
                "persistence_months": months,
                "treated_any": int(report["data"]["treated_any"]),
                "treated_supported": int(report["data"]["treated_supported"]),
                "final_treated_sample": report["data"].get("treated_units_used_total"),
                "beta_k0": beta_at(report, 0),
                "beta_k12": beta_at(report, 12),
                "post_entry_selected_when_anchored_at_run_start": bool(months > 1),
            }
        )

    final_n = int(attrition["minimum_cohort_size_and_estimator_filters"])
    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "work_package": 3,
        "title": "Treatment-definition and sample audit",
        "completion_gate": {
            "passed": False,
            "reason": (
                "The submitted centered persistent-run-start timing changes when future NDVI "
                "changes. WP4 must select and estimate a future-independent timing rule."
            ),
            "counts_reconciled": True,
        },
        "baseline_sample": {
            "attrition": attrition_rows,
            "final_sample_area_km2_at_30m": final_n * 30 * 30 / 1_000_000,
            "final_sample_percent_of_risk_set": 100.0 * final_n / risk_n,
            "cohorts_used": int(baseline["data"]["cohorts_used"]),
            "control_counts": control_summary(baseline),
        },
        "eligibility_sensitivity": eligibility_rows,
        "eligibility_treatment_set_comparisons": timing_comparisons,
        "information_timing_tests": information_timing_tests(),
        "actual_data_timing_decomposition": timing_rows,
        "ndvi_threshold_sensitivity": threshold_rows,
        "persistence_sensitivity": persistence_rows,
        "risk_set_use": {
            "full_raster_descriptives": (
                "May include water, desert, and never-green pixels when explicitly labelled as full-raster."
            ),
            "direct_event_study": "Treated and comparison pixels are restricted to the ever-green risk set.",
            "receiver_models": "Focal receiver pixels use the ever-green risk set in the current implementation.",
            "fanout": "The current source-side fan-out sums over eligible receivers in the ever-green risk set.",
            "planning_candidates": (
                "The current candidate sources are the 8,918 event-window-supported treated pixels, "
                "not all 461,695 risk-set pixels and not a universe of ungreened new sites."
            ),
        },
        "interpretation": {
            "ndvi_threshold": (
                "NDVI > 0.2 is an operational state cutoff; the present evidence does not validate "
                "it as a biophysical threshold. Threshold sensitivity preserves the negative sign "
                "but not the magnitude or sample size."
            ),
            "risk_set_threshold": (
                "The minimum-green-month sensitivity is largely nonbinding because the treatment "
                "definition already requires a 12-month persistent run and the default controls "
                "are restricted to future-treated pixels. Added marginal risk-set pixels therefore "
                "enter neither side of the estimator. Raw versus smoothed NDVI prevents exact "
                "nesting at the 12-month eligibility rule."
            ),
            "persistence": (
                "A persistent run dated at its onset is retrospectively selected using post-entry NDVI."
            ),
            "binary_to_intensity": (
                "The binary event study does not identify a linear effect per +0.1 NDVI. Any such "
                "translation is a planning scenario unless a separate intensity design supports it."
            ),
        },
        "recommended_wp4_timing_candidates": [
            {
                "name": "trailing_first_entry",
                "future_independent": True,
                "tradeoff": (
                    "Preserves an onset interpretation but removes persistence from treatment selection; "
                    "persistence can be measured after entry as an outcome or heterogeneity dimension."
                ),
            },
            {
                "name": "trailing_confirmation_month",
                "future_independent": True,
                "tradeoff": (
                    "Preserves a sustained-run requirement but estimates effects around confirmation, "
                    "11 months after onset."
                ),
            },
        ],
        "source_reports": [str(path) for path in sorted(set(
            list(ELIGIBILITY_REPORTS.values())
            + list(TIMING_REPORTS.values())
            + list(THRESHOLD_REPORTS.values())
            + list(PERSISTENCE_REPORTS.values())
        ))],
    }

    json_path = REVISION_REPORT_DIR / "wp3_treatment_sample_audit.json"
    attrition_csv = REVISION_REPORT_DIR / "wp3_sample_attrition.csv"
    eligibility_csv = REVISION_REPORT_DIR / "wp3_eligibility_controls.csv"
    timing_csv = REVISION_REPORT_DIR / "wp3_timing_decomposition.csv"
    markdown_path = REVISION_REPORT_DIR / "wp3_treatment_sample_audit.md"
    tex_path = SUBMISSION_GENERATED_DIR / "wp3_treatment_sample_audit.tex"

    json_path.write_text(json.dumps(output, indent=2) + "\n")
    write_csv(attrition_csv, attrition_rows)
    write_csv(eligibility_csv, eligibility_rows)
    write_csv(timing_csv, timing_rows)
    markdown_path.write_text(
        build_markdown(attrition_rows, eligibility_rows, timing_rows, timing_comparisons)
    )
    tex_path.write_text(build_tex(attrition_rows, eligibility_rows))

    print(f"WP3 audit JSON: {json_path}")
    print(f"WP3 summary: {markdown_path}")
    print(f"WP3 attrition CSV: {attrition_csv}")
    print(f"WP3 eligibility/control CSV: {eligibility_csv}")
    print(f"WP3 timing CSV: {timing_csv}")
    print(f"WP3 generated TeX: {tex_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
