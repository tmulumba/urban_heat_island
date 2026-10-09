#!/usr/bin/env python3
"""WP5 season-adjusted context trends and March-2020 descriptive audit.

Monthly sample means are regressed on a linear time trend and month-of-year fixed
effects.  Newey-West/HAC covariance with a 12-month lag supplies uncertainty while
allowing serial correlation in the monthly aggregate series.  The March 2020 NDVI
minimum is described but not attributed to COVID-19, irrigation, dust, clouds, or any
other cause that the available panel cannot distinguish.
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

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from ceus_climate_context import build_monthly_series
from revision_paths import REPO_DIR, REVISION_REPORT_DIR, SUBMISSION_GENERATED_DIR


FIGS_DIR = REPO_DIR / "reports" / "Figs"
SAMPLE_ORDER = ["Complete-case panel", "Ever-green risk set"]
OUTCOMES = {
    "mean_ndvi": {"label": "NDVI", "unit": "NDVI per decade", "digits": 3},
    "mean_lst": {"label": "LST", "unit": "°C per decade", "digits": 2},
}


def design_matrix(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    time_decades = np.arange(len(frame), dtype=np.float64) / 120.0
    month = frame["month_of_year"].astype(int)
    dummies = pd.get_dummies(month, prefix="month", drop_first=True, dtype=float)
    x = np.column_stack(
        [np.ones(len(frame), dtype=np.float64), time_decades, dummies.to_numpy()]
    )
    return x, ["intercept", "time_decade", *dummies.columns.tolist()]


def fit_trend(frame: pd.DataFrame, outcome: str) -> tuple[dict, np.ndarray, np.ndarray]:
    frame = frame.sort_values("date").reset_index(drop=True)
    x, names = design_matrix(frame)
    y = frame[outcome].to_numpy(dtype=np.float64)
    model = sm.OLS(y, x).fit(
        cov_type="HAC", cov_kwds={"maxlags": 12, "use_correction": True}
    )
    index = names.index("time_decade")
    slope = float(model.params[index])
    se = float(model.bse[index])
    ci = model.conf_int(alpha=0.05)[index]

    seasonal_component = x[:, 2:] @ model.params[2:]
    seasonal_center = float(np.mean(seasonal_component))
    adjusted = y - seasonal_component + seasonal_center
    trend_line = model.params[0] + x[:, 1] * slope + seasonal_center
    return (
        {
            "estimate_per_decade": slope,
            "se_hac12": se,
            "ci95": [float(ci[0]), float(ci[1])],
            "p_value": float(model.pvalues[index]),
            "n_months": int(model.nobs),
            "month_fixed_effects": True,
            "covariance": "Newey-West/HAC, 12-month lag, small-sample correction",
            "r_squared": float(model.rsquared),
        },
        adjusted,
        trend_line,
    )


def fit_complete_year_sensitivity(frame: pd.DataFrame, outcome: str) -> dict:
    """Trend in annual means for the 11 complete calendar years, 2014--2024."""
    frame = frame.copy()
    frame["year"] = frame["date"].dt.year.astype(int)
    annual = (
        frame.loc[frame["year"].between(2014, 2024)]
        .groupby("year", as_index=False)[outcome]
        .mean()
    )
    time_decades = (annual["year"].to_numpy(dtype=float) - 2014.0) / 10.0
    x = sm.add_constant(time_decades)
    model = sm.OLS(annual[outcome].to_numpy(dtype=float), x).fit(cov_type="HC1")
    ci = model.conf_int(alpha=0.05)[1]
    return {
        "estimate_per_decade": float(model.params[1]),
        "se_hc1": float(model.bse[1]),
        "ci95": [float(ci[0]), float(ci[1])],
        "p_value": float(model.pvalues[1]),
        "n_complete_years": int(model.nobs),
        "covariance": "HC1 across complete-year means",
    }


def march_2020_audit(frame: pd.DataFrame) -> dict:
    g = frame.loc[frame["sample"] == "Ever-green risk set"].sort_values("date").copy()
    target = g.loc[g["date"] == pd.Timestamp("2020-03-01")]
    if len(target) != 1:
        raise RuntimeError("Expected one March 2020 ever-green observation")
    value = float(target["mean_ndvi"].iloc[0])
    march_other = g.loc[
        (g["month_of_year"] == 3) & (g["date"] != pd.Timestamp("2020-03-01")),
        "mean_ndvi",
    ].to_numpy(dtype=np.float64)
    full = g["mean_ndvi"].to_numpy(dtype=np.float64)
    rank = int(np.argsort(full).tolist().index(int(np.where(g["date"].to_numpy() == np.datetime64("2020-03-01"))[0][0])) + 1)
    comparison_mean = float(np.mean(march_other))
    comparison_sd = float(np.std(march_other, ddof=1))
    return {
        "date": "2020-03",
        "mean_ndvi": value,
        "rank_lowest_among_all_months": rank,
        "panel_months": int(len(g)),
        "other_march_years": int(len(march_other)),
        "other_march_mean": comparison_mean,
        "other_march_sd": comparison_sd,
        "z_relative_to_other_march_years": (value - comparison_mean) / comparison_sd,
        "interpretation": (
            "Observed aggregate NDVI minimum only. The panel cannot distinguish irrigation or "
            "maintenance disruption from dust, cloud/QA, retrieval, or other contemporaneous causes."
        ),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_tex(rows: list[dict], march: dict) -> str:
    def p_value(value: float) -> str:
        return "$<0.001$" if value < 0.001 else f"{value:.3f}"

    row_lookup = {(row["sample"], row["outcome"]): row for row in rows}
    lines = []
    for sample in SAMPLE_ORDER:
        ndvi = row_lookup[(sample, "mean_ndvi")]
        lst = row_lookup[(sample, "mean_lst")]
        lines.append(
            f"{sample} & "
            f"{ndvi['estimate_per_decade']:+.3f} "
            f"[{ndvi['ci95_lower']:+.3f}, {ndvi['ci95_upper']:+.3f}] & "
            f"{p_value(ndvi['p_value'])} & "
            f"{lst['estimate_per_decade']:+.2f} "
            f"[{lst['ci95_lower']:+.2f}, {lst['ci95_upper']:+.2f}] & "
            f"{p_value(lst['p_value'])} \\\\"
        )
    return f"""% Auto-generated by scripts/phase5e_wp5_context_trends.py.
% Do not edit numerical values by hand.
\\begin{{table}}[htbp]
\\centering
\\caption{{Season-adjusted monthly context trends, April 2013--December 2024. Regressions include month-of-year fixed effects; brackets give 95\\% intervals from Newey--West/HAC covariance with a 12-month lag. These are aggregate descriptive trends, not pixel-level causal estimates.}}
\\label{{tab:wp5-context-trends}}
\\small
\\begin{{tabular}}{{lrrrr}}
\\toprule
Sample & NDVI/decade [95\\% CI] & $p$ & LST/decade (\\degC{{}}) [95\\% CI] & $p$ \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
\\\\[0.4em]
\\footnotesize{{March 2020 has the lowest aggregate NDVI in the {march['panel_months']}-month ever-green series ({march['mean_ndvi']:.3f}) and is {march['z_relative_to_other_march_years']:.2f} standard deviations below the mean of the other March observations. The panel does not identify its cause.}}
\\end{{table}}
"""


def plot_trends(
    frame: pd.DataFrame,
    adjusted: dict[str, np.ndarray],
    fitted: dict[str, np.ndarray],
    trend_rows: dict[str, dict],
    path: Path,
) -> None:
    g = frame.loc[frame["sample"] == "Ever-green risk set"].sort_values("date").reset_index(drop=True)
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 6.5), sharex=True)
    specifications = [
        ("mean_ndvi", "Season-adjusted mean NDVI", "#237a57"),
        ("mean_lst", "Season-adjusted mean LST (°C)", "#b2473e"),
    ]
    for ax, (outcome, ylabel, color) in zip(axes, specifications):
        row = trend_rows[outcome]
        ax.plot(g["date"], adjusted[outcome], color=color, linewidth=1.25, alpha=0.72)
        ax.plot(g["date"], fitted[outcome], color="#222222", linestyle="--", linewidth=2.0)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#dddddd", linewidth=0.55)
        ax.spines[["top", "right"]].set_visible(False)
        digits = OUTCOMES[outcome]["digits"]
        ax.text(
            0.01,
            0.95,
            f"Trend: {row['estimate_per_decade']:+.{digits}f} per decade\n"
            f"95% CI [{row['ci95_lower']:+.{digits}f}, {row['ci95_upper']:+.{digits}f}]",
            transform=ax.transAxes,
            va="top",
            fontsize=9,
        )

    target_date = pd.Timestamp("2020-03-01")
    target_index = int(np.where(g["date"].to_numpy() == np.datetime64(target_date))[0][0])
    axes[0].scatter(
        [target_date], [adjusted["mean_ndvi"][target_index]], color="#111111", s=30, zorder=5
    )
    axes[0].annotate(
        "March 2020 observed minimum\n(cause not identified)",
        xy=(target_date, adjusted["mean_ndvi"][target_index]),
        xytext=(pd.Timestamp("2020-08-01"), adjusted["mean_ndvi"][target_index] + 0.025),
        arrowprops={"arrowstyle": "->", "color": "#333333"},
        fontsize=8.5,
    )
    axes[1].set_xlabel("Calendar month")
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle(
        "Ever-green risk set: season-adjusted aggregate trends with HAC uncertainty",
        fontsize=13,
        weight="bold",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    REVISION_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSION_GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    monthly, sample_sizes = build_monthly_series()
    rows: list[dict] = []
    adjusted: dict[str, np.ndarray] = {}
    fitted: dict[str, np.ndarray] = {}
    evergreen_rows: dict[str, dict] = {}

    for sample in SAMPLE_ORDER:
        g = monthly.loc[monthly["sample"] == sample].sort_values("date").reset_index(drop=True)
        for outcome in OUTCOMES:
            result, adjusted_values, fitted_values = fit_trend(g, outcome)
            annual = fit_complete_year_sensitivity(g, outcome)
            row = {
                "sample": sample,
                "outcome": outcome,
                "unit": OUTCOMES[outcome]["unit"],
                **result,
                "ci95_lower": result["ci95"][0],
                "ci95_upper": result["ci95"][1],
                "annual_complete_year_estimate_per_decade": annual["estimate_per_decade"],
                "annual_complete_year_ci95_lower": annual["ci95"][0],
                "annual_complete_year_ci95_upper": annual["ci95"][1],
                "annual_complete_year_p_value": annual["p_value"],
                "annual_complete_year_n": annual["n_complete_years"],
            }
            rows.append(row)
            if sample == "Ever-green risk set":
                adjusted[outcome] = adjusted_values
                fitted[outcome] = fitted_values
                evergreen_rows[outcome] = row

    march = march_2020_audit(monthly)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "work_package": 5,
        "sample_sizes": sample_sizes,
        "model": {
            "unit": "monthly sample mean",
            "formula": "outcome_month = intercept + linear time + month-of-year fixed effects",
            "covariance": "Newey-West/HAC, 12-month lag, small-sample correction",
            "interpretation": "aggregate descriptive trend",
        },
        "trends": rows,
        "march_2020": march,
    }
    report_path = REVISION_REPORT_DIR / "wp5_context_trends.json"
    csv_path = REVISION_REPORT_DIR / "wp5_context_trends.csv"
    tex_path = SUBMISSION_GENERATED_DIR / "wp5_context_trends.tex"
    figure_path = FIGS_DIR / "wp5_context_trends.png"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    write_csv(csv_path, rows)
    tex_path.write_text(build_tex(rows, march))
    plot_trends(monthly, adjusted, fitted, evergreen_rows, figure_path)
    print(f"Saved {report_path}")
    print(f"Saved {csv_path}")
    print(f"Saved {tex_path}")
    print(f"Saved {figure_path}")


if __name__ == "__main__":
    main()
