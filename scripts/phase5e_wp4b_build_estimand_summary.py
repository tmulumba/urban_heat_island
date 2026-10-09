#!/usr/bin/env python3
"""Build the three-estimand audit, tables, and figures.

This script intentionally reads only the final, complete-prehistory reports used in
the specification decision. It does not select a specification by effect magnitude.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[1] / "reports" / "cache" / "matplotlib"),
)

import matplotlib.pyplot as plt
import numpy as np

from revision_paths import REPO_DIR, REVISION_REPORT_DIR, SUBMISSION_GENERATED_DIR


FIGS_DIR = REPO_DIR / "reports" / "Figs"

PRIMARY = {
    "key": "sustained_primary",
    "question": "Sustained-run onset",
    "role": "Primary substantive analysis",
    "file": "phase5e_wp4_group_time_wp4b_sustained_trailing3_cem5_min50_obs12.json",
    "interpretation": (
        "Descriptive temperature trajectory for pixels retrospectively shown to begin "
        "a 12-month sustained greener run; membership uses future persistence."
    ),
}

THREE_ESTIMANDS = [
    PRIMARY,
    {
        "key": "first_entry_secondary",
        "question": "First NDVI-state entry",
        "role": "Secondary identification stress test",
        "file": "phase5e_wp4_group_time_wp4b_first_trailing3_cem5_min50_obs12.json",
        "interpretation": (
            "Future-independent entry clock, but the lead and placebo diagnostics fail; "
            "no average causal adoption effect is identified."
        ),
    },
    {
        "key": "confirmation_descriptive",
        "question": "Confirmed establishment",
        "role": "Third descriptive analysis",
        "file": "phase5e_wp4_group_time_wp4b_confirm_trailing3_cem5_lst_min50.json",
        "interpretation": (
            "Incremental trajectory from the month a 12-month run becomes observable; "
            "pre-confirmation months are already exposed and are not parallel-trend tests."
        ),
    },
]

SUSTAINED_SPECIFICATIONS = [
    {
        "key": "submitted_levels",
        "label": "Centered 3-month, unweighted",
        "role": "Submitted raw-level benchmark",
        "file": "phase5e_wp4_group_time_wp4b_sustained_centered3_unweighted.json",
    },
    {
        "key": "centered_cem50",
        "label": "Centered 3-month, CEM-5, min. 50",
        "role": "Matched centered-timing sensitivity",
        "file": "phase5e_wp4_group_time_wp4b_sustained_centered3_cem5_min50_obs12.json",
    },
    {
        "key": "centered_cem200",
        "label": "Centered 3-month, CEM-5, min. 200",
        "role": "Submitted-CEM benchmark; only 3 cohorts",
        "file": "phase5e_wp4_group_time_wp4b_sustained_centered3_cem5_min200_obs12.json",
    },
    {
        "key": "trailing3_unweighted",
        "label": "Trailing 3-month, unweighted",
        "role": "Smoother-timing sensitivity",
        "file": "phase5e_wp4_group_time_wp4b_sustained_trailing3_unweighted.json",
    },
    {
        "key": "preferred",
        "label": "Trailing 3-month, CEM-5, min. 50",
        "role": "Preferred sustained descriptive specification",
        "file": "phase5e_wp4_group_time_wp4b_sustained_trailing3_cem5_min50_obs12.json",
    },
    {
        "key": "trailing5_unweighted",
        "label": "Trailing 5-month, unweighted",
        "role": "Longer-smoother sensitivity",
        "file": "phase5e_wp4_group_time_wp4b_sustained_trailing5_unweighted.json",
    },
    {
        "key": "trailing5_cem50",
        "label": "Trailing 5-month, CEM-5, min. 50",
        "role": "Longer-smoother matched sensitivity",
        "file": "phase5e_wp4_group_time_wp4b_sustained_trailing5_cem5_min50_obs12.json",
    },
    {
        "key": "trailing5_cem200",
        "label": "Trailing 5-month, CEM-5, min. 200",
        "role": "Cohort-size sensitivity",
        "file": "phase5e_wp4_group_time_wp4b_sustained_trailing5_cem5_min200_obs12.json",
    },
]


def load_report(filename: str) -> dict:
    path = REVISION_REPORT_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing final WP4b report: {path}")
    return json.loads(path.read_text())


def summarize(meta: dict) -> tuple[dict, dict]:
    report = load_report(meta["file"])
    design = report["design"]
    sample = report["sample"]
    diagnostics = report["diagnostics"]
    balance = diagnostics["pre_treatment_covariate_balance"]["overall"]
    selected = report["results"]["selected_event_times"]
    averages = diagnostics["post_event_average"]
    spatial = averages["spatial_2000m"]
    adoption = averages["adoption_month"]
    average_se = max(float(spatial["se"]), float(adoption["se"]))
    average = float(spatial["estimate"])
    placebos = {int(x["shift_months"]): x for x in diagnostics["placebo_dates"]}
    row = {
        **{key: value for key, value in meta.items() if key != "file"},
        "source_report": str(REVISION_REPORT_DIR / meta["file"]),
        "estimand": design["estimand"],
        "smooth_type": design["smooth_type"],
        "smooth_window": int(design["smooth_window"]),
        "uses_future_information": bool(design["uses_future_information"]),
        "uses_future_information_in_smoothing": bool(
            design["uses_future_information_in_smoothing"]
        ),
        "persistence_used_for_treatment_selection": bool(
            design["persistence_used_for_treatment_selection"]
        ),
        "control_weighting": design["control_weighting"],
        "cem_bins": int(design["cem_bins"]),
        "min_treated_per_cohort": int(design["min_treated_per_cohort"]),
        "match_min_pre_obs": int(design["match_min_pre_obs"]),
        "treated_units": int(sample["unique_treated_units"]),
        "control_units": int(sample["unique_control_units"]),
        "cohorts": int(sample["cohorts_used"]),
        "mean_absolute_smd": float(balance["mean_absolute_smd"]),
        "max_absolute_smd": float(balance["max_absolute_smd"]),
        "beta_k0": float(selected["0"]["beta"]),
        "se_k0": float(selected["0"]["se_conservative"]),
        "beta_k12": float(selected["12"]["beta"]),
        "se_k12": float(selected["12"]["se_conservative"]),
        "beta_k24": float(selected["24"]["beta"]),
        "se_k24": float(selected["24"]["se_conservative"]),
        "average_k0_k24": average,
        "average_se_conservative": average_se,
        "average_ci95_lower": average - 1.96 * average_se,
        "average_ci95_upper": average + 1.96 * average_se,
        "joint_lead_p": float(diagnostics["joint_lead_tests"]["adoption_month"]["p_value"]),
        "placebo_6_p": (
            None
            if placebos[6]["joint_test"]["p_value"] is None
            else float(placebos[6]["joint_test"]["p_value"])
        ),
        "placebo_12_p": (
            None
            if placebos[12]["joint_test"]["p_value"] is None
            else float(placebos[12]["joint_test"]["p_value"])
        ),
    }
    return row, report


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def f3(value: float) -> str:
    return f"{float(value):.3f}"


def fp(value: float | None) -> str:
    if value is None:
        return "---"
    value = float(value)
    if value < 0.001:
        return r"$<0.001$"
    return f"{value:.3f}"


def latex_escape(value: str) -> str:
    return value.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def build_tex(estimands: list[dict], sustained: list[dict], primary_report: dict) -> str:
    question_rows = []
    for index, row in enumerate(estimands, start=1):
        ci = f"[{f3(row['average_ci95_lower'])}, {f3(row['average_ci95_upper'])}]"
        question_rows.append(
            f"RQ{index}: {latex_escape(row['question'])} & {row['treated_units']:,} & "
            f"{row['cohorts']} & {f3(row['beta_k0'])} & {f3(row['beta_k12'])} & "
            f"{f3(row['average_k0_k24'])} & {ci} \\\\"
        )

    sustained_rows = []
    for row in sustained:
        label = latex_escape(row["label"])
        if row["key"] == "preferred":
            label = r"\textbf{" + label + "}"
        sustained_rows.append(
            f"{label} & {row['treated_units']:,} & {row['cohorts']} & "
            f"{f3(row['mean_absolute_smd'])} & {f3(row['beta_k0'])} & "
            f"{f3(row['beta_k12'])} & {f3(row['average_k0_k24'])} & "
            f"{fp(row['joint_lead_p'])} \\\\"
        )

    event_time = primary_report["results"]["event_time"]
    beta = primary_report["results"]["beta"]
    se = primary_report["results"]["se_conservative"]
    halfwidth = primary_report["results"]["simultaneous_halfwidth"]
    event_rows = []
    for target in [-12, -6, -2, 0, 6, 11, 12, 24]:
        index = event_time.index(target)
        event_rows.append(
            f"{target:+d} & {f3(beta[index])} & {f3(se[index])} & "
            f"[{f3(beta[index] - halfwidth[index])}, "
            f"{f3(beta[index] + halfwidth[index])}] \\\\"
        )

    return f"""% Auto-generated by scripts/phase5e_wp4b_build_estimand_summary.py.
% Do not edit numerical values by hand.
\\begin{{table}}[htbp]
\\centering
\\caption{{Three event-time questions with distinct information sets. RQ denotes research question: RQ1 is the primary substantive but retrospective sustained-greening description; RQ2 examines first entry using only current and past information \\newrev{{while remaining conditional on the retrospectively constructed historical-support sample}}; and RQ3 begins when a 12-month run becomes observable. The average is over $k=0,\\ldots,24$, with the 95\\% interval using the larger of the 2 km spatial-block and adoption-month standard errors. None is presented as an identified causal effect.}}
\\label{{tab:wp4-three-estimands}}
\\scriptsize
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{lrrrrrr}}
\\toprule
Question & Treated & Cohorts & $k=0$ & $k=12$ & Avg. $k=0{{:}}24$ & 95\\% CI \\\\
\\midrule
{chr(10).join(question_rows)}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table}}

\\begin{{table}}[htbp]
\\centering
\\caption{{Sustained-run specification sensitivity using raw daytime LST. Centered timing uses one future NDVI month in the smoother; every sustained-onset row also uses the following 11 months to identify a successful run retrospectively. The preferred trailing-three-month CEM specification is selected for information timing, balance, and cohort support---not effect magnitude. Lead tests reject in every specification with more than three retained cohorts; the three-cohort row is too weakly supported to serve as affirmative validation. Estimates remain descriptive.}}
\\label{{tab:wp4-sustained-spec-family}}
\\scriptsize
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{lrrrrrrr}}
\\toprule
Specification & Treated & Cohorts & Mean $|$SMD$|$ & $k=0$ & $k=12$ & Avg. $k=0{{:}}24$ & Leads $p$ \\\\
\\midrule
{chr(10).join(sustained_rows)}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table}}

\\begin{{table}}[htbp]
\\centering
\\caption{{Selected event-month estimates for the preferred sustained-run analysis. Event month zero is the onset of the retrospectively confirmed run; month 11 is the first month at which all 12 run months have been observed. Conservative standard errors take the larger of the 2 km spatial-block and adoption-month values. Simultaneous intervals cover the full event-time family.}}
\\label{{tab:wp4-sustained-selected-events}}
\\small
\\begin{{tabular}}{{rrrr}}
\\toprule
Event month $k$ & Estimate (\\degC{{}}) & Conservative SE & Simultaneous 95\\% CI \\\\
\\midrule
{chr(10).join(event_rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def style_axis(ax: plt.Axes) -> None:
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.55, alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def build_three_estimand_figure(reports: list[dict], rows: list[dict], path: Path) -> None:
    colors = ["#2369a8", "#d06a2c", "#3a8b61"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), sharex=True, sharey=True)
    for index, (ax, report, row, color) in enumerate(zip(axes, reports, rows, colors)):
        k = np.asarray(report["results"]["event_time"], dtype=float)
        beta = np.asarray(report["results"]["beta"], dtype=float)
        se = np.asarray(report["results"]["se_conservative"], dtype=float)
        half = np.asarray(report["results"]["simultaneous_halfwidth"], dtype=float)
        ax.fill_between(k, beta - half, beta + half, color=color, alpha=0.12, linewidth=0)
        ax.fill_between(k, beta - 1.96 * se, beta + 1.96 * se, color=color, alpha=0.22, linewidth=0)
        ax.plot(k, beta, color=color, linewidth=1.9)
        ax.axvline(0, color="#555555", linestyle="--", linewidth=0.9)
        if index == 0:
            ax.axvline(11, color="#777777", linestyle=":", linewidth=1.0)
            ax.text(11.5, -1.58, "run confirmed", rotation=90, va="bottom", fontsize=7.5)
        style_axis(ax)
        ax.set_title(row["question"], fontsize=10.5, weight="bold")
        ax.text(
            0.02,
            0.98,
            f"n={row['treated_units']:,}; {row['cohorts']} cohorts",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
        )
        ax.set_xlabel("Event month")
    axes[0].set_ylabel("Raw-LST group-time contrast (°C)")
    axes[0].set_ylim(-1.8, 1.15)
    fig.suptitle(
        "Temperature trajectories for three greening-event definitions",
        fontsize=13,
        weight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.015,
        "Dark shading: pointwise 95% interval; light shading: simultaneous 95% interval. "
        "Negative values indicate lower daytime LST relative to controls.",
        ha="center",
        fontsize=8.5,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_sustained_comparison_figure(rows: list[dict], path: Path) -> None:
    labels = [row["label"] for row in rows]
    y = np.arange(len(rows))
    estimates = np.asarray([row["average_k0_k24"] for row in rows])
    errors = 1.96 * np.asarray([row["average_se_conservative"] for row in rows])
    colors = ["#2369a8" if row["key"] == "preferred" else "#777777" for row in rows]
    fig, ax = plt.subplots(figsize=(9.3, 5.8))
    ax.axvline(0, color="#333333", linewidth=0.9)
    for yi, estimate, error, color in zip(y, estimates, errors, colors):
        ax.errorbar(estimate, yi, xerr=error, fmt="o", color=color, capsize=3, markersize=5)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel("Average raw-LST contrast, k=0…24 (°C)")
    ax.set_title("Sustained-run results depend on timing, matching, and cohort support", weight="bold")
    ax.grid(axis="x", color="#d9d9d9", linewidth=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_markdown(estimands: list[dict], sustained: list[dict]) -> str:
    primary = estimands[0]
    first = estimands[1]
    confirmation = estimands[2]
    submitted = next(row for row in sustained if row["key"] == "submitted_levels")
    return f"""# Sustained greening, first entry, and confirmation

## Decision

Sustained greening remains the paper's primary substantive target because an isolated
NDVI crossing is not a meaningful greening intervention in irrigation-dependent Abu
Dhabi. The primary estimate is nevertheless **descriptive**, because the onset sample is
identified retrospectively from the following 11 months of successful persistence.
First entry is retained as a secondary future-independent identification stress test,
and confirmed establishment is reported as a third descriptive question.

No member of the three-question family is promoted as an identified causal effect. The
first-entry design fails the joint-lead and placebo-date gates; the sustained-onset design
uses future persistence and also fails those diagnostics; and pre-confirmation months in
the confirmation design are already exposed.

## Three questions

| Question | Role | Treated | Cohorts | k=0 | k=12 | Average k=0…24 | Conservative 95% CI |
|---|---|---:|---:|---:|---:|---:|---:|
| Sustained-run onset | Primary descriptive | {primary['treated_units']:,} | {primary['cohorts']} | {primary['beta_k0']:+.3f} | {primary['beta_k12']:+.3f} | {primary['average_k0_k24']:+.3f} | [{primary['average_ci95_lower']:+.3f}, {primary['average_ci95_upper']:+.3f}] |
| First NDVI-state entry | Identification stress test | {first['treated_units']:,} | {first['cohorts']} | {first['beta_k0']:+.3f} | {first['beta_k12']:+.3f} | {first['average_k0_k24']:+.3f} | [{first['average_ci95_lower']:+.3f}, {first['average_ci95_upper']:+.3f}] |
| Confirmed establishment | Third descriptive view | {confirmation['treated_units']:,} | {confirmation['cohorts']} | {confirmation['beta_k0']:+.3f} | {confirmation['beta_k12']:+.3f} | {confirmation['average_k0_k24']:+.3f} | [{confirmation['average_ci95_lower']:+.3f}, {confirmation['average_ci95_upper']:+.3f}] |

## Submitted raw-level estimate check

The submitted raw-level specification is computationally reproducible. Under the
strengthened implementation it gives {submitted['beta_k0']:+.3f}°C at run onset and
{submitted['beta_k12']:+.3f}°C at month 12, closely matching the submitted −0.49°C and
−1.08°C values. Its average k=0…24 contrast is {submitted['average_k0_k24']:+.3f}°C.
These exact raw-level values did **not** rely on the full-panel anomaly climatology.

They are not preferred because centered smoothing uses the next month's NDVI, sustained
membership uses the following 11 months, pre-event balance is weak (mean |SMD|
{submitted['mean_absolute_smd']:.3f}), there are only {submitted['cohorts']} estimable
cohorts, and the joint-lead/placebo diagnostics reject. Strengthened dependence-robust
uncertainty is also much larger than the submitted pixel-level SEs.

## Preferred sustained specification

The preferred sustained descriptive specification uses a trailing three-month mean,
five-bin CEM, 12 complete pre-event observations, and a 50-treated-pixel post-match
cohort minimum. It retains {primary['treated_units']:,} treated pixels across
{primary['cohorts']} cohorts, with mean |SMD| {primary['mean_absolute_smd']:.3f}. The
average k=0…24 contrast is {primary['average_k0_k24']:+.3f}°C (conservative 95% CI
{primary['average_ci95_lower']:+.3f} to {primary['average_ci95_upper']:+.3f}). At the
first month at which the 12-month run is fully observed (k=11), the estimate is about
−0.556°C.

The 50-pixel minimum is used because a 200-pixel threshold after five-bin matching leaves
only one eligible trailing-three-month cohort, which cannot support the planned lead,
placebo, or cohort-heterogeneity diagnostics. The choice is recorded as a support rule,
not an effect-size choice.

## Interpretation boundary

- The sustained-onset path describes successful establishment from its retrospectively
  dated beginning. It is scientifically useful for Abu Dhabi, but not a causal effect of
  initiating greening at month zero.
- The first-entry path is the relevant adoption-timing audit. Its near-zero average and
  failed diagnostics do not establish either zero cooling or a causal cooling effect.
- The confirmation path describes additional change after establishment becomes known.
  Its pre-confirmation coefficients are exposure build-up, not parallel-trend evidence.
- Raw LST remains the outcome. The anomaly-normalization concern is separate from the
  validity of the submitted raw-level numbers.
"""


def main() -> None:
    REVISION_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSION_GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    estimand_rows: list[dict] = []
    estimand_reports: list[dict] = []
    for meta in THREE_ESTIMANDS:
        row, report = summarize(meta)
        estimand_rows.append(row)
        estimand_reports.append(report)

    sustained_rows: list[dict] = []
    sustained_reports: dict[str, dict] = {}
    for meta in SUSTAINED_SPECIFICATIONS:
        row, report = summarize(meta)
        sustained_rows.append(row)
        sustained_reports[meta["key"]] = report

    # Guard the conceptual and implementation decisions used in the manuscript.
    assert estimand_rows[0]["persistence_used_for_treatment_selection"]
    assert not estimand_rows[0]["uses_future_information_in_smoothing"]
    assert not estimand_rows[1]["uses_future_information"]
    assert sustained_rows[0]["uses_future_information_in_smoothing"]
    assert sustained_rows[0]["treated_units"] == 2486
    assert abs(sustained_rows[0]["beta_k0"] + 0.49) < 0.03
    assert abs(sustained_rows[0]["beta_k12"] + 1.08) < 0.03
    assert estimand_rows[0]["cohorts"] >= 20

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "work_package": 4,
        "status": "analysis complete",
        "decision": {
            "primary_substantive_estimand": "retrospectively confirmed sustained-run onset",
            "primary_interpretation": "descriptive successful-establishment trajectory",
            "secondary_estimand": "first NDVI-state entry",
            "secondary_role": "future-independent identification stress test",
            "third_estimand": "confirmed establishment",
            "causal_direct_effect_identified": False,
            "raw_lst_remains_outcome": True,
            "submitted_levels_reproduced": True,
            "submitted_levels_affected_by_full_panel_climatology": False,
        },
        "three_estimands": estimand_rows,
        "sustained_specification_family": sustained_rows,
    }
    (REVISION_REPORT_DIR / "wp4_estimand_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    (REVISION_REPORT_DIR / "wp4_estimand_audit.md").write_text(
        build_markdown(estimand_rows, sustained_rows)
    )
    write_csv(
        REVISION_REPORT_DIR / "wp4_three_estimands.csv", estimand_rows
    )
    write_csv(
        REVISION_REPORT_DIR / "wp4_sustained_specifications.csv",
        sustained_rows,
    )
    (SUBMISSION_GENERATED_DIR / "wp4_direct_summary.tex").write_text(
        build_tex(estimand_rows, sustained_rows, sustained_reports["preferred"])
    )
    build_three_estimand_figure(
        estimand_reports,
        estimand_rows,
        FIGS_DIR / "wp4_three_estimands.png",
    )
    build_sustained_comparison_figure(
        sustained_rows,
        FIGS_DIR / "wp4_sustained_specification_comparison.png",
    )

    print("Saved direct-temperature summary artifacts:")
    for path in [
        REVISION_REPORT_DIR / "wp4_estimand_audit.json",
        REVISION_REPORT_DIR / "wp4_estimand_audit.md",
        REVISION_REPORT_DIR / "wp4_three_estimands.csv",
        REVISION_REPORT_DIR / "wp4_sustained_specifications.csv",
        SUBMISSION_GENERATED_DIR / "wp4_direct_summary.tex",
        FIGS_DIR / "wp4_three_estimands.png",
        FIGS_DIR / "wp4_sustained_specification_comparison.png",
    ]:
        print(f"- {path}")


if __name__ == "__main__":
    main()
