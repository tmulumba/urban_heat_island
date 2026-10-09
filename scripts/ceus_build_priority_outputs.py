#!/usr/bin/env python3
"""
Build CEUS planning outputs from existing Phase 5e and Phase 6 artifacts.

Outputs:
  - reports/Figs/ceus_priority_map.png
  - reports/Figs/ceus_priority_typology.png
  - reports/Figs/ceus_top_zones.png
  - reports/ceus_priority_tiles.csv
  - reports/ceus_priority_selected_tiles_with_zones.csv
  - reports/ceus_priority_zones.csv
  - reports/ceus_priority_outputs_summary.json
  - reports/generated_tex/ceus_top_priority_zones_table.tex
  - reports/generated_tex/ceus_benefit_decomposition_table.tex

Design choices implemented here:
  - Candidate universe: supported Phase 5e treated sources only.
  - Spatial aggregation: 1 km planning tiles.
  - Zone score:
      0.4 * standardized summer heat burden
    + 0.4 * standardized mean fan-out
    + 0.2 * standardized log(1 + supported source count)
  - High-priority zones: connected components of tiles at or above the
    chosen score quantile threshold.

Direct-benefit decomposition:
  - Convert the Phase 5e baseline direct effect at k=0 into a per +0.1 NDVI
    benchmark using the observed event-time NDVI jump at adoption.
  - This makes the direct benchmark commensurate with the Phase 6 fan-out
    footprint, which is already reported per +0.1 NDVI.
"""

from __future__ import annotations

import json
import math
import os
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).parent.parent / "reports" / "cache" / "matplotlib"),
)

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from revision_paths import SUBMISSION_GENERATED_DIR


REPO_DIR = Path(__file__).parent.parent
REPORT_DIR = REPO_DIR / "reports"
FIGS_DIR = REPORT_DIR / "Figs"
PAPER_GENERATED_DIR = SUBMISSION_GENERATED_DIR
PANEL_PATH = REPO_DIR / "data" / "analysis" / "panel_enriched.parquet"
FANOUT_PATH = REPORT_DIR / "phase6_fanout_footprint_final.parquet"
PHASE5E_REPORT_PATH = REPORT_DIR / "phase5e_event_study_extensive_report_final.json"
PRETRENDS_PATH = REPORT_DIR / "phase5e_pretrends_validation_summary_final.json"


@dataclass(frozen=True)
class Params:
    tile_meters: int = 1000
    zone_quantile: float = 0.90
    top_zone_count: int = 10
    w_heat: float = 0.4
    w_fanout: float = 0.4
    w_density: float = 0.2
    summer_months: tuple[int, ...] = (5, 6, 7, 8, 9)
    tag: str = "ceus"


def zscore(series: pd.Series) -> pd.Series:
    std = float(series.std(ddof=0))
    if std == 0.0 or math.isnan(std):
        return pd.Series(np.zeros(len(series), dtype=np.float64), index=series.index)
    return (series - float(series.mean())) / std


def format_zone_label(rank: int) -> str:
    return f"Z{rank:02d}"


def classify_typology(heat: pd.Series, fanout: pd.Series) -> pd.Series:
    heat_med = float(heat.median())
    fan_med = float(fanout.median())

    def _classify(row: pd.Series) -> str:
        h = "High heat" if float(row["summer_lst_mean"]) >= heat_med else "Low heat"
        f = "High fan-out" if float(row["fanout_mean"]) >= fan_med else "Low fan-out"
        return f"{h} / {f}"

    df = pd.DataFrame({"summer_lst_mean": heat, "fanout_mean": fanout})
    return df.apply(_classify, axis=1)


def component_context(typology: str, tiles: int, n_sources: int) -> str:
    size_desc = "large cluster" if tiles >= 8 else "mid-size cluster" if tiles >= 3 else "local cluster"
    return f"{typology}; {tiles}-tile {size_desc}; {n_sources} supported sources"


def load_direct_benchmark() -> dict[str, float]:
    phase5e = json.loads(PHASE5E_REPORT_PATH.read_text())
    pretrends = json.loads(PRETRENDS_PATH.read_text())

    k = phase5e["results"]["k"]
    beta = phase5e["results"]["beta"]
    try:
        k0_idx = k.index(0)
    except ValueError as exc:
        raise RuntimeError("Could not locate k=0 in Phase 5e report.") from exc

    beta_k0 = abs(float(beta[k0_idx]))
    ndvi_jump = float(pretrends["diagnostics"]["ndvi_jump_k0_minus_k_1"])
    if ndvi_jump <= 0:
        raise RuntimeError("Non-positive NDVI jump at adoption; cannot scale direct effect.")

    direct_per_0p1_ndvi = beta_k0 / ndvi_jump * 0.1
    return {
        "beta_k0_abs_degC": beta_k0,
        "ndvi_jump_k0_minus_k_1": ndvi_jump,
        "direct_cooling_per_0p1_ndvi": direct_per_0p1_ndvi,
    }


def load_supported_sources() -> pd.DataFrame:
    cols = [
        "pixel_id",
        "lon",
        "lat",
        "in_risk_set",
        "treated_phase5e_supported",
        "decay_cooling_per_0p1_ndvi",
        "decay_fanout_receivers",
    ]
    df = pd.read_parquet(FANOUT_PATH, columns=cols)
    df = df.loc[df["treated_phase5e_supported"]].copy()
    if df.empty:
        raise RuntimeError("No supported treated sources found in fan-out parquet.")
    return df


def attach_summer_heat(df: pd.DataFrame, params: Params) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("cand", df[["pixel_id"]])
    month_list = ",".join(str(m) for m in params.summer_months)
    q = f"""
        SELECT
            p.pixel_id,
            AVG(p.lst) AS summer_lst_mean,
            COUNT(*) AS summer_obs
        FROM read_parquet('{PANEL_PATH.as_posix()}') AS p
        JOIN cand USING (pixel_id)
        WHERE p.lst IS NOT NULL
          AND p.month IN ({month_list})
        GROUP BY p.pixel_id
    """
    heat = con.execute(q).fetchdf()
    out = df.merge(heat, on="pixel_id", how="left", validate="1:1")
    if out["summer_lst_mean"].isna().any():
        missing = int(out["summer_lst_mean"].isna().sum())
        raise RuntimeError(f"Missing summer heat burden for {missing} supported source pixels.")
    return out


def add_tile_ids(df: pd.DataFrame, tile_meters: int) -> pd.DataFrame:
    mean_lat = float(df["lat"].mean())
    meters_per_deg_lat = 110574.0
    meters_per_deg_lon = 111320.0 * math.cos(math.radians(mean_lat))
    x_m = df["lon"].to_numpy(dtype=np.float64, copy=False) * meters_per_deg_lon
    y_m = df["lat"].to_numpy(dtype=np.float64, copy=False) * meters_per_deg_lat
    out = df.copy()
    out["tile_x"] = np.floor(x_m / tile_meters).astype(np.int32)
    out["tile_y"] = np.floor(y_m / tile_meters).astype(np.int32)
    return out


def build_tiles(df: pd.DataFrame, params: Params) -> pd.DataFrame:
    out = df.copy()
    out["heat_z"] = zscore(out["summer_lst_mean"])
    out["fanout_z"] = zscore(out["decay_cooling_per_0p1_ndvi"])
    out["pixel_priority"] = params.w_heat * out["heat_z"] + params.w_fanout * out["fanout_z"]

    tiles = (
        out.groupby(["tile_x", "tile_y"], as_index=False)
        .agg(
            n_sources=("pixel_id", "size"),
            lon=("lon", "mean"),
            lat=("lat", "mean"),
            summer_lst_mean=("summer_lst_mean", "mean"),
            fanout_mean=("decay_cooling_per_0p1_ndvi", "mean"),
            fanout_total=("decay_cooling_per_0p1_ndvi", "sum"),
            mean_receivers=("decay_fanout_receivers", "mean"),
            priority_mean=("pixel_priority", "mean"),
        )
        .sort_values(["tile_y", "tile_x"])
        .reset_index(drop=True)
    )

    tiles["heat_score_z"] = zscore(tiles["summer_lst_mean"])
    tiles["fanout_score_z"] = zscore(tiles["fanout_mean"])
    tiles["density_score_z"] = zscore(np.log1p(tiles["n_sources"]))
    tiles["zone_score"] = (
        params.w_heat * tiles["heat_score_z"]
        + params.w_fanout * tiles["fanout_score_z"]
        + params.w_density * tiles["density_score_z"]
    )
    tiles["typology"] = classify_typology(tiles["summer_lst_mean"], tiles["fanout_mean"])
    return tiles


def build_connected_zones(tiles: pd.DataFrame, params: Params, direct_benchmark: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    threshold = float(tiles["zone_score"].quantile(params.zone_quantile))
    selected = tiles.loc[tiles["zone_score"] >= threshold].copy()
    coord_to_idx = {
        (int(row.tile_x), int(row.tile_y)): idx
        for idx, row in selected.iterrows()
    }

    visited: set[tuple[int, int]] = set()
    components: list[list[tuple[int, int]]] = []

    for coord in coord_to_idx:
        if coord in visited:
            continue
        q: deque[tuple[int, int]] = deque([coord])
        visited.add(coord)
        comp: list[tuple[int, int]] = []
        while q:
            x, y = q.popleft()
            comp.append((x, y))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nxt = (x + dx, y + dy)
                    if nxt in coord_to_idx and nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
        components.append(comp)

    zone_rows: list[dict] = []
    tile_rows: list[pd.DataFrame] = []
    direct_per_0p1 = float(direct_benchmark["direct_cooling_per_0p1_ndvi"])

    for comp_id, comp in enumerate(components, start=1):
        comp_set = set(comp)
        mask = selected.apply(lambda r: (int(r.tile_x), int(r.tile_y)) in comp_set, axis=1)
        sub = selected.loc[mask].copy()

        n_sources = int(sub["n_sources"].sum())
        own_cooling = n_sources * direct_per_0p1
        neighbor_cooling = float(sub["fanout_total"].sum())
        total_footprint = own_cooling + neighbor_cooling
        typology = str(classify_typology(pd.Series([float(np.average(sub["summer_lst_mean"], weights=sub["n_sources"]))]),
                                         pd.Series([float(np.average(sub["fanout_mean"], weights=sub["n_sources"]))])).iloc[0])

        zone_rows.append(
            {
                "raw_zone_id": comp_id,
                "tiles": int(len(sub)),
                "n_sources": n_sources,
                "lon": float(np.average(sub["lon"], weights=sub["n_sources"])),
                "lat": float(np.average(sub["lat"], weights=sub["n_sources"])),
                "summer_lst_mean": float(np.average(sub["summer_lst_mean"], weights=sub["n_sources"])),
                "fanout_mean": float(np.average(sub["fanout_mean"], weights=sub["n_sources"])),
                "fanout_total": neighbor_cooling,
                "mean_receivers": float(np.average(sub["mean_receivers"], weights=sub["n_sources"])),
                "mean_score": float(sub["zone_score"].mean()),
                "sum_score": float(sub["zone_score"].sum()),
                "direct_cooling_per_0p1_ndvi": direct_per_0p1,
                "own_cooling_footprint": own_cooling,
                "neighbor_cooling_footprint": neighbor_cooling,
                "total_cooling_footprint": total_footprint,
                "spillover_share": neighbor_cooling / total_footprint if total_footprint > 0 else np.nan,
                "typology": typology,
                "context": component_context(typology, int(len(sub)), n_sources),
            }
        )

        sub["raw_zone_id"] = comp_id
        tile_rows.append(sub)

    zones = pd.DataFrame(zone_rows).sort_values(["sum_score", "n_sources"], ascending=False).reset_index(drop=True)
    zones["zone_rank"] = np.arange(1, len(zones) + 1, dtype=np.int32)
    zones["zone_label"] = zones["zone_rank"].map(format_zone_label)

    selected_with_zones = pd.concat(tile_rows, ignore_index=True).merge(
        zones[["raw_zone_id", "zone_rank", "zone_label"]],
        on="raw_zone_id",
        how="left",
        validate="m:1",
    )

    return selected_with_zones, zones


def plot_priority_map(tiles: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 7.2))
    sizes = 20 + 3.0 * np.sqrt(tiles["n_sources"].to_numpy(dtype=np.float64))
    sc = ax.scatter(
        tiles["lon"],
        tiles["lat"],
        c=tiles["zone_score"],
        cmap="YlOrRd",
        s=sizes,
        marker="s",
        linewidths=0.0,
        alpha=0.9,
    )
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("Priority score")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linewidth=0.3, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_typology(tiles: pd.DataFrame, out_path: Path) -> None:
    colors = {
        "High heat / High fan-out": "#c0392b",
        "High heat / Low fan-out": "#e67e22",
        "Low heat / High fan-out": "#2980b9",
        "Low heat / Low fan-out": "#95a5a6",
    }
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    heat_med = float(tiles["summer_lst_mean"].median())
    fan_med = float(tiles["fanout_mean"].median())

    for label, sub in tiles.groupby("typology"):
        ax.scatter(
            sub["summer_lst_mean"],
            sub["fanout_mean"],
            s=18 + 3.2 * np.sqrt(sub["n_sources"].to_numpy(dtype=np.float64)),
            c=colors.get(label, "#7f8c8d"),
            alpha=0.78,
            edgecolors="none",
            label=label,
        )

    ax.axvline(heat_med, color="black", linestyle="--", linewidth=0.9, alpha=0.65)
    ax.axhline(fan_med, color="black", linestyle="--", linewidth=0.9, alpha=0.65)
    ax.set_xlabel("Mean summer LST of candidate tile ($^\\circ$C)")
    ax.set_ylabel("Mean fan-out footprint (receiver-$^\\circ$C per +0.1 NDVI)")
    ax.grid(True, linewidth=0.3, alpha=0.25)
    ax.legend(frameon=False, fontsize=9, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_top_zones(tiles: pd.DataFrame, selected: pd.DataFrame, zones: pd.DataFrame, out_path: Path, top_n: int) -> None:
    top = zones.head(top_n).copy()
    top_lookup = {int(r.raw_zone_id): int(r.zone_rank) for _, r in top.iterrows()}
    highlight = selected.loc[selected["raw_zone_id"].isin(top["raw_zone_id"])].copy()
    highlight["zone_rank"] = highlight["raw_zone_id"].map(top_lookup)

    fig, ax = plt.subplots(figsize=(8.4, 7.2))
    ax.scatter(
        tiles["lon"],
        tiles["lat"],
        s=18 + 2.0 * np.sqrt(tiles["n_sources"].to_numpy(dtype=np.float64)),
        c="#d9d9d9",
        marker="s",
        linewidths=0.0,
        alpha=0.65,
    )

    cmap = plt.get_cmap("tab10")
    for rank, sub in highlight.groupby("zone_rank"):
        color = cmap((int(rank) - 1) % 10)
        ax.scatter(
            sub["lon"],
            sub["lat"],
            s=28 + 4.0 * np.sqrt(sub["n_sources"].to_numpy(dtype=np.float64)),
            c=[color],
            marker="s",
            edgecolors="black",
            linewidths=0.25,
            alpha=0.95,
        )

    for _, row in top.iterrows():
        ax.text(
            float(row["lon"]),
            float(row["lat"]),
            str(int(row["zone_rank"])),
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="circle,pad=0.22", facecolor="black", edgecolor="white", linewidth=0.4),
        )

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linewidth=0.3, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def latex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )


def write_top_zones_table(zones: pd.DataFrame, out_path: Path, top_n: int) -> None:
    top = zones.head(top_n).copy()
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Top-ranked planning zones (1 km connected components of high-priority tiles)}",
        "\\label{tab:ceus-top-priority-zones}",
        "\\small",
        "\\begin{tabular}{p{1.2cm}p{1.3cm}p{1.8cm}p{1.7cm}p{1.5cm}p{4.0cm}}",
        "\\toprule",
        "\\textbf{Zone} & \\textbf{Tiles} & \\textbf{Summer LST} & \\textbf{Mean fan-out} & \\textbf{Score} & \\textbf{Context} \\\\",
        "\\midrule",
    ]

    for _, row in top.iterrows():
        lines.append(
            f"{row['zone_label']} & "
            f"{int(row['tiles'])} & "
            f"{row['summer_lst_mean']:.2f} & "
            f"{row['fanout_mean']:.2f} & "
            f"{row['sum_score']:.2f} & "
            f"{latex_escape(str(row['context']))} \\\\"
        )

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\\\[0.4em]",
            "\\footnotesize{Candidate zones are built from the supported directly treated source subset. The ranking score uses 0.4 weight on standardized summer heat burden, 0.4 on standardized mean fan-out, and 0.2 on standardized log source count. Direct cooling is common across candidate sources in the current design and therefore enters the benefit decomposition rather than the ranking columns.}",
            "\\end{table}",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n")


def write_benefit_decomposition_table(zones: pd.DataFrame, out_path: Path, top_n: int) -> None:
    top = zones.head(top_n).copy()
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Total-benefit decomposition for top planning zones}",
        "\\label{tab:ceus-benefit-decomposition}",
        "\\small",
        "\\begin{tabular}{p{1.2cm}p{1.3cm}p{2.0cm}p{2.1cm}p{2.1cm}p{1.6cm}}",
        "\\toprule",
        "\\textbf{Zone} & \\textbf{Sources} & \\textbf{Own-pixel} & \\textbf{Neighbor} & \\textbf{Total} & \\textbf{Spillover share} \\\\",
        "\\midrule",
    ]

    for _, row in top.iterrows():
        lines.append(
            f"{row['zone_label']} & "
            f"{int(row['n_sources'])} & "
            f"{row['own_cooling_footprint']:.1f} & "
            f"{row['neighbor_cooling_footprint']:.1f} & "
            f"{row['total_cooling_footprint']:.1f} & "
            f"{100.0 * row['spillover_share']:.0f}\\% \\\\"
        )

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\\\[0.4em]",
            "\\footnotesize{Own-pixel cooling uses a contemporaneous direct benchmark converted to $0.95~^\\circ$C per +0.1 \\ndvi{} from the baseline direct event study and the observed \\ndvi{} jump at adoption. Neighbor cooling is the summed source-side fan-out footprint, already expressed in receiver-$^\\circ$C per +0.1 \\ndvi{}. Total footprint adds the two components for each zone.}",
            "\\end{table}",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    params = Params()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    direct_benchmark = load_direct_benchmark()
    supported = load_supported_sources()
    supported = attach_summer_heat(supported, params)
    supported = add_tile_ids(supported, params.tile_meters)
    tiles = build_tiles(supported, params)
    selected_tiles, zones = build_connected_zones(tiles, params, direct_benchmark)

    tiles_csv = REPORT_DIR / "ceus_priority_tiles.csv"
    selected_tiles_csv = REPORT_DIR / "ceus_priority_selected_tiles_with_zones.csv"
    zones_csv = REPORT_DIR / "ceus_priority_zones.csv"
    summary_json = REPORT_DIR / "ceus_priority_outputs_summary.json"

    tiles.to_csv(tiles_csv, index=False)
    selected_tiles.to_csv(selected_tiles_csv, index=False)
    zones.to_csv(zones_csv, index=False)

    plot_priority_map(tiles, FIGS_DIR / "ceus_priority_map.png")
    plot_typology(tiles, FIGS_DIR / "ceus_priority_typology.png")
    plot_top_zones(tiles, selected_tiles, zones, FIGS_DIR / "ceus_top_zones.png", params.top_zone_count)

    write_top_zones_table(zones, PAPER_GENERATED_DIR / "ceus_top_priority_zones_table.tex", params.top_zone_count)
    write_benefit_decomposition_table(zones, PAPER_GENERATED_DIR / "ceus_benefit_decomposition_table.tex", params.top_zone_count)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "params": {
            **asdict(params),
            "summer_months": list(params.summer_months),
        },
        "candidate_universe": {
            "definition": "supported Phase 5e treated sources",
            "n_supported_sources": int(len(supported)),
            "n_priority_tiles": int(len(tiles)),
            "n_high_priority_connected_zones": int(len(zones)),
        },
        "direct_benchmark": direct_benchmark,
        "artifacts": {
            "priority_tiles_csv": str(tiles_csv),
            "priority_selected_tiles_with_zones_csv": str(selected_tiles_csv),
            "priority_zones_csv": str(zones_csv),
            "priority_map_figure": str(FIGS_DIR / "ceus_priority_map.png"),
            "priority_typology_figure": str(FIGS_DIR / "ceus_priority_typology.png"),
            "top_zones_figure": str(FIGS_DIR / "ceus_top_zones.png"),
            "top_zones_table_tex": str(PAPER_GENERATED_DIR / "ceus_top_priority_zones_table.tex"),
            "benefit_decomposition_table_tex": str(PAPER_GENERATED_DIR / "ceus_benefit_decomposition_table.tex"),
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2) + "\n")

    print("Built CEUS planning outputs:")
    print(f"  Tiles CSV: {tiles_csv}")
    print(f"  Selected tiles CSV: {selected_tiles_csv}")
    print(f"  Zones CSV: {zones_csv}")
    print(f"  Priority map: {FIGS_DIR / 'ceus_priority_map.png'}")
    print(f"  Typology plot: {FIGS_DIR / 'ceus_priority_typology.png'}")
    print(f"  Top zones map: {FIGS_DIR / 'ceus_top_zones.png'}")
    print(f"  Top zones table: {PAPER_GENERATED_DIR / 'ceus_top_priority_zones_table.tex'}")
    print(f"  Benefit table: {PAPER_GENERATED_DIR / 'ceus_benefit_decomposition_table.tex'}")


if __name__ == "__main__":
    main()
