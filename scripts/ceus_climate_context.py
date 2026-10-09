#!/usr/bin/env python3
"""
Generate CEUS climate-context figures and summary table for the paper.

Outputs:
  - reports/Figs/ceus_lst_climatology_context.png
  - reports/Figs/ceus_ndvi_lst_seasonality_comparison.png
  - reports/Figs/ceus_ndvi_lst_timeseries_evergreen_context.png
  - reports/generated_tex/ceus_climate_context_table.tex
  - reports/ceus_climate_context_summary.json
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).parent.parent / "reports" / "cache" / "matplotlib"),
)

import duckdb
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from revision_paths import SUBMISSION_GENERATED_DIR


REPO_DIR = Path(__file__).resolve().parent.parent
PANEL_PATH = REPO_DIR / "data" / "analysis" / "panel_enriched.parquet"
REPORT_DIR = REPO_DIR / "reports"
FIGS_DIR = REPORT_DIR / "Figs"
PAPER_GENERATED_DIR = SUBMISSION_GENERATED_DIR
SUMMARY_JSON = REPORT_DIR / "ceus_climate_context_summary.json"

NDVI_THRESHOLD = 0.2
MIN_GREEN_MONTHS = 3
SUMMER_MONTHS = {5, 6, 7, 8, 9}
JJA_MONTHS = {6, 7, 8}
WINTER_MONTHS = {12, 1, 2}
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SAMPLE_ORDER = ["Complete-case panel", "Ever-green risk set"]
SAMPLE_COLORS = {
    "Complete-case panel": "#c0392b",
    "Ever-green risk set": "#1f6f8b",
}
SEASON_VARIANTS = [
    ("May--Sep", SUMMER_MONTHS, "Heat-mitigation window"),
    ("JJA", JJA_MONTHS, "Climatological summer"),
]


def month_name(month: int) -> str:
    return MONTH_NAMES[int(month) - 1]


def find_riskset_meta() -> dict:
    cache_dir = REPORT_DIR / "cache" / "phase5e"
    for meta_path in sorted(cache_dir.glob("riskset_*.json")):
        meta = json.loads(meta_path.read_text())
        rs = meta.get("risk_set", {})
        if (
            float(rs.get("ndvi_threshold")) == NDVI_THRESHOLD
            and int(rs.get("min_green_months")) == MIN_GREEN_MONTHS
            and rs.get("test_pixels", None) is None
        ):
            return meta
    raise FileNotFoundError(
        "Could not locate the cached Phase 5e risk-set matrices for ndvi_threshold=0.2 and min_green_months=3."
    )


def time_index_frame() -> pd.DataFrame:
    periods = pd.period_range("2013-04", "2024-12", freq="M")
    return pd.DataFrame(
        {
            "date": periods.to_timestamp(),
            "year": periods.year.astype(int),
            "month_of_year": periods.month.astype(int),
        }
    )


def build_evergreen_monthly_from_cache() -> tuple[pd.DataFrame, int]:
    meta = find_riskset_meta()
    pixel_ids = np.load(meta["artifacts"]["pixel_ids_path"], mmap_mode="r")
    ndvi = np.load(meta["artifacts"]["ndvi_path"], mmap_mode="r")
    lst = np.load(meta["artifacts"]["lst_path"], mmap_mode="r")

    valid = (~np.isnan(ndvi)) & (~np.isnan(lst))
    counts = valid.sum(axis=0).astype(np.int64)
    ndvi_sum = np.where(valid, ndvi, 0.0).sum(axis=0, dtype=np.float64)
    lst_sum = np.where(valid, lst, 0.0).sum(axis=0, dtype=np.float64)

    mean_ndvi = np.divide(ndvi_sum, counts, out=np.full_like(ndvi_sum, np.nan), where=counts > 0)
    mean_lst = np.divide(lst_sum, counts, out=np.full_like(lst_sum, np.nan), where=counts > 0)

    out = time_index_frame()
    out["sample"] = "Ever-green risk set"
    out["mean_ndvi"] = mean_ndvi
    out["mean_lst"] = mean_lst
    out["n_obs"] = counts
    return out, int(pixel_ids.shape[0])


def build_monthly_series() -> tuple[pd.DataFrame, dict[str, int]]:
    con = duckdb.connect()
    query = f"""
        WITH
        complete_case AS (
            SELECT
                year,
                month_of_year,
                AVG(ndvi) AS mean_ndvi,
                AVG(lst) AS mean_lst,
                COUNT(*) AS n_obs
            FROM read_parquet('{PANEL_PATH.as_posix()}')
            WHERE ndvi IS NOT NULL
              AND lst IS NOT NULL
            GROUP BY year, month_of_year
        )
        SELECT
            'Complete-case panel' AS sample,
            year,
            month_of_year,
            mean_ndvi,
            mean_lst,
            n_obs
        FROM complete_case
        ORDER BY year, month_of_year
    """
    complete_case = con.execute(query).fetchdf()
    con.close()

    complete_case["date"] = pd.to_datetime(
        complete_case["year"].astype(int).astype(str)
        + "-"
        + complete_case["month_of_year"].astype(int).astype(str)
        + "-01"
    )
    evergreen, evergreen_n = build_evergreen_monthly_from_cache()

    df = pd.concat([complete_case, evergreen], ignore_index=True)
    sizes = {
        "Complete-case panel": 5_854_791,
        "Ever-green risk set": evergreen_n,
    }
    return df, sizes


def build_climatology(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["sample", "month_of_year"], as_index=False)
        .agg(
            mean_ndvi=("mean_ndvi", "mean"),
            mean_lst=("mean_lst", "mean"),
            std_lst=("mean_lst", "std"),
            min_lst=("mean_lst", "min"),
            max_lst=("mean_lst", "max"),
            n_years=("mean_lst", "size"),
        )
        .sort_values(["sample", "month_of_year"])
        .reset_index(drop=True)
    )
    corr_map = (
        grouped.groupby("sample")[["mean_ndvi", "mean_lst"]]
        .apply(lambda g: np.corrcoef(g["mean_ndvi"], g["mean_lst"])[0, 1])
        .to_dict()
    )
    grouped["corr_sample"] = grouped["sample"].map(corr_map)
    return grouped


def build_summary(clim: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    summary_rows: list[dict] = []
    monthly_patterns: dict[str, dict] = {}

    for sample in SAMPLE_ORDER:
        g_clim = clim.loc[clim["sample"] == sample].sort_values("month_of_year")
        g_monthly = monthly.loc[monthly["sample"] == sample].sort_values("date")

        winter_mean = float(g_clim.loc[g_clim["month_of_year"].isin(WINTER_MONTHS), "mean_lst"].mean())
        annual_mean = float(g_clim["mean_lst"].mean())
        mean_monthly_interannual_sd = float(g_clim["std_lst"].mean())
        climatology_range = float(g_clim["mean_lst"].max() - g_clim["mean_lst"].min())

        season_stats: dict[str, dict] = {}
        for label, hot_months, _ in SEASON_VARIANTS:
            hot_mean = float(g_clim.loc[g_clim["month_of_year"].isin(hot_months), "mean_lst"].mean())
            season_stats[label] = {
                "hot_mean_lst": hot_mean,
                "hot_winter_gap": hot_mean - winter_mean,
            }

        summary_rows.append(
            {
                "sample": sample,
                "annual_mean_lst": annual_mean,
                "winter_mean_lst": winter_mean,
                "mean_monthly_interannual_sd": mean_monthly_interannual_sd,
                "monthly_climatology_range": climatology_range,
                "season_variants": season_stats,
            }
        )

        peak_ndvi_idx = int(g_clim["mean_ndvi"].idxmax())
        trough_ndvi_idx = int(g_clim["mean_ndvi"].idxmin())
        peak_lst_idx = int(g_clim["mean_lst"].idxmax())
        trough_lst_idx = int(g_clim["mean_lst"].idxmin())

        slope_ndvi, intercept_ndvi = np.polyfit(np.arange(len(g_monthly)), g_monthly["mean_ndvi"], 1)
        slope_lst, intercept_lst = np.polyfit(np.arange(len(g_monthly)), g_monthly["mean_lst"], 1)
        ndvi_trend_per_decade = float(slope_ndvi * 12 * 10)
        lst_trend_per_decade = float(slope_lst * 12 * 10)
        min_ndvi_row = g_monthly.loc[g_monthly["mean_ndvi"].idxmin()]

        monthly_patterns[sample] = {
            "corr_monthly_ndvi_lst": float(np.corrcoef(g_clim["mean_ndvi"], g_clim["mean_lst"])[0, 1]),
            "peak_ndvi_month": month_name(int(g_clim.loc[peak_ndvi_idx, "month_of_year"])),
            "peak_ndvi_value": float(g_clim.loc[peak_ndvi_idx, "mean_ndvi"]),
            "trough_ndvi_month": month_name(int(g_clim.loc[trough_ndvi_idx, "month_of_year"])),
            "trough_ndvi_value": float(g_clim.loc[trough_ndvi_idx, "mean_ndvi"]),
            "peak_lst_month": month_name(int(g_clim.loc[peak_lst_idx, "month_of_year"])),
            "peak_lst_value": float(g_clim.loc[peak_lst_idx, "mean_lst"]),
            "trough_lst_month": month_name(int(g_clim.loc[trough_lst_idx, "month_of_year"])),
            "trough_lst_value": float(g_clim.loc[trough_lst_idx, "mean_lst"]),
            "ndvi_trend_per_decade": ndvi_trend_per_decade,
            "lst_trend_per_decade": lst_trend_per_decade,
            "min_ndvi_date": pd.Timestamp(min_ndvi_row["date"]).strftime("%Y-%m"),
            "min_ndvi_value": float(min_ndvi_row["mean_ndvi"]),
            "summer_mean_ndvi": float(g_clim.loc[g_clim["month_of_year"].isin(SUMMER_MONTHS), "mean_ndvi"].mean()),
            "winter_mean_ndvi": float(g_clim.loc[g_clim["month_of_year"].isin(WINTER_MONTHS), "mean_ndvi"].mean()),
            "jja_mean_ndvi": float(g_clim.loc[g_clim["month_of_year"].isin(JJA_MONTHS), "mean_ndvi"].mean()),
        }

    return {"rows": summary_rows, "patterns": monthly_patterns}


def plot_lst_climatology(clim: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    months = np.arange(1, 13)

    ax.axvspan(0.5, 2.5, color="#cfe8ff", alpha=0.35, zorder=0)
    ax.axvspan(11.5, 12.5, color="#cfe8ff", alpha=0.35, zorder=0)
    ax.axvspan(4.5, 9.5, color="#ffd7b5", alpha=0.28, zorder=0)

    for sample in SAMPLE_ORDER:
        g = clim.loc[clim["sample"] == sample].sort_values("month_of_year")
        color = SAMPLE_COLORS[sample]
        ax.fill_between(
            months,
            g["min_lst"].to_numpy(),
            g["max_lst"].to_numpy(),
            color=color,
            alpha=0.14,
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            months,
            g["mean_lst"].to_numpy(),
            color=color,
            linewidth=2.4,
            marker="o",
            markersize=5.5,
            label=sample,
            zorder=3,
        )

    ax.text(1.5, ax.get_ylim()[1] if ax.has_data() else 0, "")
    ax.set_xlim(1, 12)
    ax.set_xticks(months)
    ax.set_xticklabels(MONTH_NAMES)
    ax.set_ylabel("Mean monthly LST (°C)")
    ax.set_xlabel("Month")
    ax.set_title("Abu Dhabi monthly LST climatology, 2013–2024")
    ax.grid(True, axis="y", linewidth=0.35, alpha=0.35)
    ax.legend(frameon=False, loc="upper left")

    ymin, ymax = ax.get_ylim()
    ax.text(7.0, ymax - 0.08 * (ymax - ymin), "Hot season (May–Sep)", ha="center", va="top", fontsize=10)
    ax.text(1.65, ymin + 0.08 * (ymax - ymin), "Cool season", ha="center", va="bottom", fontsize=9)
    ax.text(12.0, ymin + 0.08 * (ymax - ymin), "Cool season", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_seasonality_comparison(clim: pd.DataFrame, sample_sizes: dict[str, int], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9), sharex=True)
    months = np.arange(1, 13)

    panel_samples = ["Complete-case panel", "Ever-green risk set"]
    ndvi_colors = {"Complete-case panel": "#2e7d32", "Ever-green risk set": "#1b7f5a"}
    lst_colors = {"Complete-case panel": "#c0392b", "Ever-green risk set": "#8e2d5d"}

    for ax, sample in zip(axes, panel_samples):
        g = clim.loc[clim["sample"] == sample].sort_values("month_of_year")
        ax.axvspan(0.5, 2.5, color="#cfe8ff", alpha=0.28, zorder=0)
        ax.axvspan(11.5, 12.5, color="#cfe8ff", alpha=0.28, zorder=0)
        ax.axvspan(4.5, 9.5, color="#ffd7b5", alpha=0.22, zorder=0)

        ax.plot(
            months,
            g["mean_ndvi"].to_numpy(),
            color=ndvi_colors[sample],
            marker="o",
            linewidth=2.1,
            markersize=5.0,
        )
        ax.set_ylabel("Mean NDVI", color=ndvi_colors[sample])
        ax.tick_params(axis="y", labelcolor=ndvi_colors[sample])
        ax.set_xticks(months)
        ax.set_xticklabels(MONTH_NAMES, rotation=0)
        ax.grid(True, axis="y", linewidth=0.35, alpha=0.35)

        ax2 = ax.twinx()
        ax2.plot(
            months,
            g["mean_lst"].to_numpy(),
            color=lst_colors[sample],
            marker="s",
            linestyle="--",
            linewidth=2.0,
            markersize=4.6,
        )
        ax2.set_ylabel("Mean LST (°C)", color=lst_colors[sample])
        ax2.tick_params(axis="y", labelcolor=lst_colors[sample])

        corr = float(np.corrcoef(g["mean_ndvi"], g["mean_lst"])[0, 1])
        ax.set_title(
            f"{sample}\n({sample_sizes[sample]:,} pixels, monthly $r={corr:+.2f}$)",
            fontsize=11,
        )
        ax.set_xlim(1, 12)

    fig.suptitle("Monthly NDVI–LST seasonality by sample", y=1.02, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_timeseries(monthly: pd.DataFrame, out_path: Path) -> None:
    df = monthly.loc[monthly["sample"] == "Ever-green risk set"].sort_values("date").copy()
    x = np.arange(len(df), dtype=float)
    ndvi_fit = np.poly1d(np.polyfit(x, df["mean_ndvi"], 1))
    lst_fit = np.poly1d(np.polyfit(x, df["mean_lst"], 1))
    covid_date = pd.Timestamp("2020-03-01")

    fig, axes = plt.subplots(2, 1, figsize=(10.6, 6.4), sharex=True)

    axes[0].plot(df["date"], df["mean_ndvi"], color="#1b7f5a", linewidth=1.8)
    axes[0].plot(df["date"], ndvi_fit(x), color="#0b4f35", linestyle="--", linewidth=2.0)
    axes[0].axvline(covid_date, color="#7f8c8d", linestyle=":", linewidth=1.2)
    axes[0].scatter([covid_date], [float(df.loc[df["date"] == covid_date, "mean_ndvi"].iloc[0])], color="#0b4f35", s=28, zorder=4)
    axes[0].set_ylabel("Mean NDVI")
    axes[0].set_title("Ever-green risk set: year-month NDVI and LST, April 2013–December 2024")
    axes[0].grid(True, axis="y", linewidth=0.35, alpha=0.35)

    axes[1].plot(df["date"], df["mean_lst"], color="#c0392b", linewidth=1.8)
    axes[1].plot(df["date"], lst_fit(x), color="#7b241c", linestyle="--", linewidth=2.0)
    axes[1].axvline(covid_date, color="#7f8c8d", linestyle=":", linewidth=1.2)
    axes[1].set_ylabel("Mean LST (°C)")
    axes[1].set_xlabel("Year")
    axes[1].grid(True, axis="y", linewidth=0.35, alpha=0.35)

    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_table(summary: dict, out_path: Path) -> None:
    row_lookup = {row["sample"]: row for row in summary["rows"]}
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Climate-context summary for the Abu Dhabi panel}",
        "\\label{tab:ceus-climate-context}",
        "\\footnotesize",
        "\\begin{tabular}{p{3.2cm}rrrrr}",
        "\\toprule",
        "\\textbf{Sample} & \\textbf{Annual} & \\textbf{Hot} & \\textbf{Cool} & \\textbf{Hot$-$cool} & \\textbf{Mean interannual} \\\\",
        " & \\textbf{mean} & \\textbf{season} & \\textbf{season} & \\textbf{gap} & \\textbf{standard deviation} \\\\",
        "\\midrule",
    ]

    for idx, (label, _, descriptor) in enumerate(SEASON_VARIANTS):
        if idx > 0:
            lines.extend(["\\midrule", f"\\multicolumn{{6}}{{l}}{{\\textit{{{descriptor}: {label}}}}} \\\\", "\\midrule"])
        else:
            lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{descriptor}: {label}}}}} \\\\")
            lines.append("\\midrule")

        for sample in SAMPLE_ORDER:
            row = row_lookup[sample]
            variant = row["season_variants"][label]
            lines.append(
                f"{sample} & "
                f"{row['annual_mean_lst']:.1f} & "
                f"{variant['hot_mean_lst']:.1f} & "
                f"{row['winter_mean_lst']:.1f} & "
                f"{variant['hot_winter_gap']:.1f} & "
                f"{row['mean_monthly_interannual_sd']:.2f} \\\\"
            )

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\\\[0.4em]",
            "\\footnotesize{The upper panel defines the hot season as May--Sep, while the lower panel uses June--August (JJA), the standard climatological summer; the cool season is Dec--Feb in both panels. The reported means are based on month-specific climatological averages from the April 2013--December 2024 panel; January--March climatology uses 2014--2024 because the panel begins in April 2013. ``Mean interannual standard deviation'' is the average across calendar months of the standard deviation in year-specific monthly mean \\lst{}.}",
            "\\end{table}",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n")


def write_summary_json(summary: dict, sample_sizes: dict[str, int]) -> None:
    out = {
        "sample_sizes": sample_sizes,
        "season_definitions": {
            "summer_months": sorted(SUMMER_MONTHS),
            "jja_months": sorted(JJA_MONTHS),
            "winter_months": sorted(WINTER_MONTHS),
        },
        "summary": summary,
    }
    SUMMARY_JSON.write_text(json.dumps(out, indent=2))


def main() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    monthly, sample_sizes = build_monthly_series()
    climatology = build_climatology(monthly)
    summary = build_summary(climatology, monthly)

    plot_lst_climatology(climatology, FIGS_DIR / "ceus_lst_climatology_context.png")
    plot_seasonality_comparison(climatology, sample_sizes, FIGS_DIR / "ceus_ndvi_lst_seasonality_comparison.png")
    plot_timeseries(monthly, FIGS_DIR / "ceus_ndvi_lst_timeseries_evergreen_context.png")
    write_table(summary, PAPER_GENERATED_DIR / "ceus_climate_context_table.tex")
    write_summary_json(summary, sample_sizes)

    print("Wrote climate-context outputs:")
    print("  reports/Figs/ceus_lst_climatology_context.png")
    print("  reports/Figs/ceus_ndvi_lst_seasonality_comparison.png")
    print("  reports/Figs/ceus_ndvi_lst_timeseries_evergreen_context.png")
    print("  reports/generated_tex/ceus_climate_context_table.tex")
    print("  reports/ceus_climate_context_summary.json")
    print("\nSummary rows:")
    for row in summary["rows"]:
        print(row)
    print("\nPattern summary:")
    for sample, vals in summary["patterns"].items():
        print(sample, vals)


if __name__ == "__main__":
    main()
