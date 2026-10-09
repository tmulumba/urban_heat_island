#!/usr/bin/env python3
"""WP8 audit of the submitted fan-out and planning transformation.

The submitted planning layer combined a binary direct event-study contrast with a
coefficient-scaled receiver-geometry quantity.  WP4, WP6, and WP7 no longer support
interpreting either ingredient as an additive causal cooling response.  This script
therefore:

* reconciles the submitted and revised source universes;
* reproduces the submitted 0.95 C per +0.1 NDVI arithmetic without endorsing it as an
  identified dose response;
* strips the legacy spatial coefficient from fan-out and audits the remaining
  dimensionless receiver-support geometry;
* tests weights, 500/1000/2000 m tiles, 5/10/20 percent cutoffs, no-density and
  no-reach ablations, and mean-versus-sum connected-zone ranking; and
* maps specification stability for historical sustained-greening support pixels.

The outputs are diagnostic and scenario-based.  They do not rank genuinely new sites
and do not estimate total cooling, monetary value, or a municipal investment optimum.
"""

from __future__ import annotations

import json
import math
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[1] / "reports" / "cache" / "matplotlib"),
)

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.stats import spearmanr

from revision_paths import REPO_DIR, REVISION_REPORT_DIR, SUBMISSION_GENERATED_DIR


REPORT_DIR = REPO_DIR / "reports"
FIGS_DIR = REPORT_DIR / "Figs"
PANEL_PATH = REPO_DIR / "data" / "analysis" / "panel_enriched.parquet"
FANOUT_PATH = REPORT_DIR / "phase6_fanout_footprint_final.parquet"
LEGACY_EVENT_PATH = REPORT_DIR / "phase5e_event_study_extensive_report_final.json"
LEGACY_PRETREND_PATH = REPORT_DIR / "phase5e_pretrends_validation_summary_final.json"
LEGACY_ZONE_PATH = REPORT_DIR / "ceus_priority_zones.csv"
PREFERRED_TIMING_PATH = (
    REPORT_DIR / "phase5e_treatment_times_extensive_wp4b_trailing3_sustained_onset.parquet"
)
LEGACY_TIMING_PATH = REPORT_DIR / "phase5e_treatment_times_extensive_final.parquet"
PREFERRED_REPORT_PATH = (
    REVISION_REPORT_DIR
    / "phase5e_wp4_group_time_wp4b_sustained_trailing3_cem5_min50_obs12.json"
)
PHASE5E_CACHE_DIR = REPORT_DIR / "cache" / "phase5e"

START_TIME_IDX = 2013 * 12 + 4
T_MONTHS = 141
K_PRE = 12
K_POST = 24
TILE_SCALES = (500, 1000, 2000)
CUTOFFS = (0.05, 0.10, 0.20)
REFERENCE_SCALE = 1000
REFERENCE_CUTOFF = 0.10
SUMMER_MONTHS = (5, 6, 7, 8, 9)

SCORE_VARIANTS: dict[str, dict[str, object]] = {
    "submitted_reference": {
        "label": "Submitted reference: 0.4 heat / 0.4 reach / 0.2 density",
        "weights": (0.4, 0.4, 0.2),
    },
    "no_density": {
        "label": "No density: 0.5 heat / 0.5 reach",
        "weights": (0.5, 0.5, 0.0),
    },
    "heat_heavy": {
        "label": "Heat-heavy: 0.6 heat / 0.2 reach / 0.2 density",
        "weights": (0.6, 0.2, 0.2),
    },
    "no_reach": {
        "label": "No reach: 2/3 heat / 1/3 density",
        "weights": (2.0 / 3.0, 0.0, 1.0 / 3.0),
    },
    "heat_only": {
        "label": "Heat only",
        "weights": (1.0, 0.0, 0.0),
    },
    "equal_components": {
        "label": "Equal heat / reach / density",
        "weights": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    },
}


def zscore(values: pd.Series) -> pd.Series:
    values = values.astype(float)
    sd = float(values.std(ddof=0))
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - float(values.mean())) / sd


def find_riskset_meta() -> dict[str, object]:
    """Locate the complete NDVI=0.2, three-month risk-set cache semantically."""
    for path in sorted(PHASE5E_CACHE_DIR.glob("riskset_*.json")):
        meta = json.loads(path.read_text())
        risk_set = meta.get("risk_set", {})
        if (
            float(risk_set.get("ndvi_threshold", -1)) == 0.2
            and int(risk_set.get("min_green_months", -1)) == 3
            and risk_set.get("test_pixels") is None
        ):
            return meta
    raise FileNotFoundError(
        "No complete NDVI=0.2, three-month risk-set cache was found. "
        "Run phase5e_event_study_extensive.py --tag final first."
    )


def finite_summary(values: np.ndarray) -> dict[str, float | int | None]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0, "mean": None, "sd": None, "p05": None, "p25": None,
                "median": None, "p75": None, "p95": None, "min": None, "max": None}
    return {
        "n": int(x.size),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
        "p05": float(np.quantile(x, 0.05)),
        "p25": float(np.quantile(x, 0.25)),
        "median": float(np.quantile(x, 0.50)),
        "p75": float(np.quantile(x, 0.75)),
        "p95": float(np.quantile(x, 0.95)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


def exact_top_mask(scores: pd.Series, share: float) -> pd.Series:
    n_keep = max(1, int(math.ceil(float(share) * len(scores))))
    order = scores.rank(method="first", ascending=False).astype(int)
    return order <= n_keep


def supported_mask(timing: pd.DataFrame) -> np.ndarray:
    t0 = timing["t0_time_idx"].to_numpy(dtype=np.int64, copy=False)
    rel = t0 - START_TIME_IDX
    return (t0 >= 0) & (rel >= K_PRE) & (rel <= T_MONTHS - 1 - K_POST)


def load_source_universe() -> tuple[pd.DataFrame, dict[str, object]]:
    preferred_timing = pd.read_parquet(PREFERRED_TIMING_PATH)
    legacy_timing = pd.read_parquet(LEGACY_TIMING_PATH)
    preferred_supported = set(
        preferred_timing.loc[supported_mask(preferred_timing), "pixel_id"].astype(int)
    )
    legacy_supported = set(
        legacy_timing.loc[supported_mask(legacy_timing), "pixel_id"].astype(int)
    )
    legacy_relative_t0 = (
        legacy_timing.loc[supported_mask(legacy_timing), "t0_time_idx"].to_numpy(dtype=np.int64)
        - START_TIME_IDX
    )
    _, legacy_cohort_counts = np.unique(legacy_relative_t0, return_counts=True)
    legacy_estimating_pixels = int(legacy_cohort_counts[legacy_cohort_counts >= 200].sum())

    cols = [
        "pixel_id", "lon", "lat", "in_risk_set", "treated_phase5e_supported",
        "decay_fanout_multiplier", "decay_fanout_receivers",
        "decay_cooling_per_0p1_ndvi",
    ]
    geometry = pd.read_parquet(FANOUT_PATH, columns=cols)
    source = geometry.loc[geometry["pixel_id"].isin(preferred_supported)].copy()
    source = source.rename(
        columns={
            "decay_fanout_multiplier": "support_reach",
            "decay_fanout_receivers": "eligible_receiver_count",
            "decay_cooling_per_0p1_ndvi": "legacy_scaled_fanout",
        }
    )
    if len(source) != len(preferred_supported):
        raise RuntimeError("Fan-out geometry does not cover every preferred supported source")

    preferred_report = json.loads(PREFERRED_REPORT_PATH.read_text())
    universe = {
        "ever_green_risk_pixels": int(len(preferred_timing)),
        "submitted_timed_sustained_pixels": int((legacy_timing.t0_time_idx >= 0).sum()),
        "submitted_full_window_pixels": int(len(legacy_supported)),
        "submitted_estimating_pixels": legacy_estimating_pixels,
        "preferred_timed_sustained_pixels": int((preferred_timing.t0_time_idx >= 0).sum()),
        "preferred_full_window_pixels": int(len(preferred_supported)),
        "preferred_estimating_pixels": int(
            preferred_report["sample"]["unique_treated_units"]
        ),
        "preferred_estimating_cohorts": int(preferred_report["sample"]["cohorts_used"]),
        "supported_universe_intersection": int(len(preferred_supported & legacy_supported)),
        "submitted_only_supported": int(len(legacy_supported - preferred_supported)),
        "preferred_only_supported": int(len(preferred_supported - legacy_supported)),
        "scope": (
            "Historical pixels retrospectively observed to begin a 12-month sustained "
            "greener run with complete event-window support; not ungreened candidate sites."
        ),
    }
    return source.sort_values("pixel_id").reset_index(drop=True), universe


def attach_heat(source: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("source_ids", source[["pixel_id"]])
    months = ",".join(str(x) for x in SUMMER_MONTHS)
    query = f"""
        SELECT p.pixel_id,
               AVG(p.lst) AS may_sep_lst_mean,
               COUNT(p.lst) AS may_sep_lst_observations
        FROM read_parquet('{PANEL_PATH.as_posix()}') p
        JOIN source_ids s USING (pixel_id)
        WHERE p.month IN ({months}) AND p.lst IS NOT NULL
        GROUP BY p.pixel_id
    """
    heat = con.execute(query).fetchdf()
    con.close()
    out = source.merge(heat, on="pixel_id", how="left", validate="1:1")
    if out["may_sep_lst_mean"].isna().any():
        raise RuntimeError("Missing May-September LST for a historical support pixel")
    return out


def ndvi_jump_audit() -> tuple[dict[str, object], pd.DataFrame]:
    meta = find_riskset_meta()
    pixel_ids = np.load(meta["artifacts"]["pixel_ids_path"], mmap_mode="r")
    ndvi = np.load(meta["artifacts"]["ndvi_path"], mmap_mode="r")
    if ndvi.shape != (len(pixel_ids), T_MONTHS):
        raise RuntimeError("Unexpected risk-set NDVI cache shape")

    def aligned_t0(path: Path) -> np.ndarray:
        timing = pd.read_parquet(path).sort_values("pixel_id")
        if not np.array_equal(timing.pixel_id.to_numpy(), pixel_ids):
            timing = timing.set_index("pixel_id").loc[pixel_ids].reset_index()
        absolute = timing.t0_time_idx.to_numpy(dtype=np.int64)
        return np.where(absolute >= 0, absolute - START_TIME_IDX, -1).astype(np.int32)

    def jumps(t0: np.ndarray, mask: np.ndarray, smoother: str) -> pd.DataFrame:
        rows = np.flatnonzero(mask)
        times = t0[rows]
        raw_now = np.asarray(ndvi[rows, times], dtype=float)
        raw_prev = np.asarray(ndvi[rows, times - 1], dtype=float)
        if smoother == "centered3":
            smooth_now = np.mean(
                np.stack([ndvi[rows, times - 1], ndvi[rows, times], ndvi[rows, times + 1]]),
                axis=0,
            )
            smooth_prev = np.mean(
                np.stack([ndvi[rows, times - 2], ndvi[rows, times - 1], ndvi[rows, times]]),
                axis=0,
            )
        elif smoother == "trailing3":
            smooth_now = np.mean(
                np.stack([ndvi[rows, times - 2], ndvi[rows, times - 1], ndvi[rows, times]]),
                axis=0,
            )
            smooth_prev = np.mean(
                np.stack([ndvi[rows, times - 3], ndvi[rows, times - 2], ndvi[rows, times - 1]]),
                axis=0,
            )
        else:
            raise ValueError(smoother)
        return pd.DataFrame(
            {
                "pixel_id": np.asarray(pixel_ids[rows], dtype=np.int64),
                "raw_jump_k0_minus_km1": raw_now - raw_prev,
                "smoothed_jump_k0_minus_km1": smooth_now - smooth_prev,
            }
        )

    legacy_t0 = aligned_t0(LEGACY_TIMING_PATH)
    legacy_supported = (
        (legacy_t0 >= K_PRE) & (legacy_t0 <= T_MONTHS - 1 - K_POST)
    )
    cohorts, counts = np.unique(legacy_t0[legacy_supported], return_counts=True)
    legacy_used_cohorts = cohorts[counts >= 200]
    legacy_used = legacy_supported & np.isin(legacy_t0, legacy_used_cohorts)

    preferred_t0 = aligned_t0(PREFERRED_TIMING_PATH)
    preferred_supported = (
        (preferred_t0 >= K_PRE) & (preferred_t0 <= T_MONTHS - 1 - K_POST)
    )

    legacy_jumps = jumps(legacy_t0, legacy_used, "centered3")
    legacy_jumps.insert(0, "sample", "submitted_estimating_2486")
    preferred_jumps = jumps(preferred_t0, preferred_supported, "trailing3")
    preferred_jumps.insert(0, "sample", "preferred_full_support_8939")
    detail = pd.concat([legacy_jumps, preferred_jumps], ignore_index=True)

    legacy_event = json.loads(LEGACY_EVENT_PATH.read_text())
    legacy_pretrend = json.loads(LEGACY_PRETREND_PATH.read_text())
    k = list(legacy_event["results"]["k"])
    beta_k0 = abs(float(legacy_event["results"]["beta"][k.index(0)]))
    reported_jump = float(legacy_pretrend["diagnostics"]["ndvi_jump_k0_minus_k_1"])
    converted = beta_k0 / reported_jump * 0.1
    audit = {
        "submitted_beta_k0_abs_degC": beta_k0,
        "submitted_reported_mean_smoothed_ndvi_jump": reported_jump,
        "submitted_arithmetic": "abs(beta_k0) / mean_jump * 0.1",
        "submitted_converted_degC_per_0p1_ndvi": converted,
        "submitted_estimating_jump_distribution": {
            "smoothed": finite_summary(legacy_jumps.smoothed_jump_k0_minus_km1.to_numpy()),
            "raw": finite_summary(legacy_jumps.raw_jump_k0_minus_km1.to_numpy()),
        },
        "preferred_full_support_jump_distribution": {
            "smoothed": finite_summary(preferred_jumps.smoothed_jump_k0_minus_km1.to_numpy()),
            "raw": finite_summary(preferred_jumps.raw_jump_k0_minus_km1.to_numpy()),
        },
        "interpretation": (
            "The ratio reconciles the submitted arithmetic but is not an identified "
            "linear dose response: the direct design assigns a binary sustained-run event, "
            "the denominator is a sample-average threshold-crossing jump, and intensity "
            "heterogeneity was not randomized or modeled."
        ),
    }
    return audit, detail


def add_projected_coordinates(source: pd.DataFrame) -> pd.DataFrame:
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32640", always_xy=True)
    east, north = transformer.transform(source.lon.to_numpy(), source.lat.to_numpy())
    out = source.copy()
    out["easting_m"] = np.asarray(east, dtype=float)
    out["northing_m"] = np.asarray(north, dtype=float)
    return out


def build_tiles(source: pd.DataFrame, tile_m: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    mapped = source.copy()
    mapped["tile_x"] = np.floor(mapped.easting_m / tile_m).astype(np.int32)
    mapped["tile_y"] = np.floor(mapped.northing_m / tile_m).astype(np.int32)
    mapped["tile_id"] = (
        str(tile_m) + "m_" + mapped.tile_x.astype(str) + "_" + mapped.tile_y.astype(str)
    )
    tiles = (
        mapped.groupby(["tile_id", "tile_x", "tile_y"], as_index=False)
        .agg(
            source_count=("pixel_id", "size"),
            lon=("lon", "mean"),
            lat=("lat", "mean"),
            easting_m=("easting_m", "mean"),
            northing_m=("northing_m", "mean"),
            may_sep_lst_mean=("may_sep_lst_mean", "mean"),
            support_reach_mean=("support_reach", "mean"),
            eligible_receiver_count_mean=("eligible_receiver_count", "mean"),
            legacy_scaled_fanout_mean=("legacy_scaled_fanout", "mean"),
        )
        .sort_values(["tile_y", "tile_x"])
        .reset_index(drop=True)
    )
    tiles["tile_m"] = tile_m
    tiles["heat_z"] = zscore(tiles.may_sep_lst_mean)
    tiles["reach_z"] = zscore(tiles.support_reach_mean)
    tiles["density_z"] = zscore(np.log1p(tiles.source_count))
    for key, spec in SCORE_VARIANTS.items():
        wh, wr, wd = spec["weights"]
        tiles[f"score_{key}"] = (
            wh * tiles.heat_z + wr * tiles.reach_z + wd * tiles.density_z
        )
        tiles[f"rank_{key}"] = tiles[f"score_{key}"].rank(
            method="first", ascending=False
        ).astype(int)
        denom = max(1, len(tiles) - 1)
        tiles[f"percentile_{key}"] = 1.0 - (tiles[f"rank_{key}"] - 1) / denom
    return tiles, mapped[["pixel_id", "tile_id"]]


def top_zone_source_set(
    tiles: pd.DataFrame,
    mapping: pd.DataFrame,
    score_col: str,
    cutoff: float = REFERENCE_CUTOFF,
    top_n: int = 10,
) -> set[int]:
    """Return sources falling inside the highest-mean connected selected zones.

    Zone labels are not stable when weights change, so spatial source overlap is a
    reproducible comparison of the resulting top-zone footprints.
    """
    selected = tiles.loc[exact_top_mask(tiles[score_col], cutoff)].copy()
    by_coord = {
        (int(row.tile_x), int(row.tile_y)): str(row.tile_id)
        for row in selected.itertuples()
    }
    visited: set[tuple[int, int]] = set()
    zone_rows: list[tuple[float, set[str]]] = []
    for start in sorted(by_coord):
        if start in visited:
            continue
        queue: deque[tuple[int, int]] = deque([start])
        visited.add(start)
        component: set[tuple[int, int]] = set()
        while queue:
            x, y = queue.popleft()
            component.add((x, y))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    neighbor = (x + dx, y + dy)
                    if neighbor in by_coord and neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
        tile_ids = {by_coord[x] for x in component}
        mean_score = float(selected.loc[selected.tile_id.isin(tile_ids), score_col].mean())
        zone_rows.append((mean_score, tile_ids))
    chosen_tiles: set[str] = set()
    for _, tile_ids in sorted(zone_rows, key=lambda item: item[0], reverse=True)[:top_n]:
        chosen_tiles.update(tile_ids)
    return set(mapping.loc[mapping.tile_id.isin(chosen_tiles), "pixel_id"].astype(int))


def ranking_sensitivity(
    tiles_by_scale: dict[int, pd.DataFrame], source: pd.DataFrame,
    mapping_by_scale: dict[int, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    source_scenarios: list[pd.DataFrame] = []
    base_source = mapping_by_scale[REFERENCE_SCALE].merge(
        tiles_by_scale[REFERENCE_SCALE][
            ["tile_id", "percentile_submitted_reference"]
        ], on="tile_id", how="left"
    ).rename(columns={"percentile_submitted_reference": "base_source_percentile"})
    base_source = base_source[["pixel_id", "base_source_percentile"]]

    for tile_m, tiles in tiles_by_scale.items():
        ref_score = tiles["score_submitted_reference"]
        ref_top = exact_top_mask(ref_score, REFERENCE_CUTOFF)
        ref_zone_sources = top_zone_source_set(
            tiles, mapping_by_scale[tile_m], "score_submitted_reference"
        )
        for variant, spec in SCORE_VARIANTS.items():
            score_col = f"score_{variant}"
            score = tiles[score_col]
            top = exact_top_mask(score, REFERENCE_CUTOFF)
            inter = int((ref_top & top).sum())
            union = int((ref_top | top).sum())
            source_percentiles = mapping_by_scale[tile_m].merge(
                tiles[["tile_id", f"percentile_{variant}"]], on="tile_id", how="left"
            ).merge(base_source, on="pixel_id", how="left")
            source_rho = float(
                spearmanr(
                    source_percentiles.base_source_percentile,
                    source_percentiles[f"percentile_{variant}"],
                ).statistic
            )
            variant_zone_sources = top_zone_source_set(
                tiles, mapping_by_scale[tile_m], score_col
            )
            zone_intersection = len(ref_zone_sources & variant_zone_sources)
            zone_union = len(ref_zone_sources | variant_zone_sources)
            rows.append(
                {
                    "tile_m": tile_m,
                    "tile_count": int(len(tiles)),
                    "variant": variant,
                    "label": spec["label"],
                    "w_heat": spec["weights"][0],
                    "w_reach": spec["weights"][1],
                    "w_density": spec["weights"][2],
                    "tile_rank_rho_vs_within_scale_reference": float(
                        spearmanr(ref_score, score).statistic
                    ),
                    "source_rank_rho_vs_1km_reference": source_rho,
                    "top10_reference_n": int(ref_top.sum()),
                    "top10_variant_n": int(top.sum()),
                    "top10_intersection": inter,
                    "top10_overlap_coefficient": inter / min(int(ref_top.sum()), int(top.sum())),
                    "top10_jaccard": inter / union,
                    "top10_zone_source_reference_n": int(len(ref_zone_sources)),
                    "top10_zone_source_variant_n": int(len(variant_zone_sources)),
                    "top10_zone_source_intersection": int(zone_intersection),
                    "top10_zone_source_overlap_coefficient": (
                        zone_intersection
                        / min(len(ref_zone_sources), len(variant_zone_sources))
                    ),
                    "top10_zone_source_jaccard": zone_intersection / zone_union,
                }
            )

            scored_map = mapping_by_scale[tile_m].merge(
                tiles[["tile_id", score_col]], on="tile_id", how="left"
            )
            for cutoff in CUTOFFS:
                selected_ids = set(
                    tiles.loc[exact_top_mask(tiles[score_col], cutoff), "tile_id"]
                )
                tmp = scored_map[["pixel_id"]].copy()
                tmp["tile_m"] = tile_m
                tmp["variant"] = variant
                tmp["cutoff"] = cutoff
                tmp["selected"] = scored_map.tile_id.isin(selected_ids).astype(int)
                source_scenarios.append(tmp)

    sensitivity = pd.DataFrame(rows)
    long = pd.concat(source_scenarios, ignore_index=True)
    stability = (
        long.groupby("pixel_id", as_index=False)
        .agg(
            scenario_count=("selected", "size"),
            selected_scenarios=("selected", "sum"),
            selection_frequency=("selected", "mean"),
        )
        .merge(source[["pixel_id", "lon", "lat"]], on="pixel_id", how="left")
    )
    conditions = [
        stability.selection_frequency >= 0.75,
        stability.selection_frequency >= 0.50,
        stability.selection_frequency >= 0.25,
        stability.selection_frequency > 0.0,
    ]
    labels = ["stable_high", "conditional_high", "sensitive", "rarely_selected"]
    stability["stability_class"] = np.select(conditions, labels, default="never_selected")
    return sensitivity, stability, long


def scale_cutoff_sensitivity(
    tiles_by_scale: dict[int, pd.DataFrame],
    mapping_by_scale: dict[int, pd.DataFrame],
) -> pd.DataFrame:
    base_tiles = tiles_by_scale[REFERENCE_SCALE]
    base_selected_ids = set(
        base_tiles.loc[
            exact_top_mask(base_tiles.score_submitted_reference, REFERENCE_CUTOFF),
            "tile_id",
        ]
    )
    base_sources = set(
        mapping_by_scale[REFERENCE_SCALE].loc[
            mapping_by_scale[REFERENCE_SCALE].tile_id.isin(base_selected_ids), "pixel_id"
        ].astype(int)
    )
    rows: list[dict[str, object]] = []
    for tile_m, tiles in tiles_by_scale.items():
        mapping = mapping_by_scale[tile_m]
        for cutoff in CUTOFFS:
            selected = tiles.loc[
                exact_top_mask(tiles.score_submitted_reference, cutoff)
            ].copy()
            ids = set(selected.tile_id)
            selected_sources = set(mapping.loc[mapping.tile_id.isin(ids), "pixel_id"].astype(int))
            intersection = len(base_sources & selected_sources)
            union = len(base_sources | selected_sources)
            # Count connected selected components without assigning a normative rank.
            coordinates = {(int(r.tile_x), int(r.tile_y)) for r in selected.itertuples()}
            visited: set[tuple[int, int]] = set()
            components = 0
            for start in sorted(coordinates):
                if start in visited:
                    continue
                components += 1
                queue: deque[tuple[int, int]] = deque([start])
                visited.add(start)
                while queue:
                    x, y = queue.popleft()
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            if dx == 0 and dy == 0:
                                continue
                            neighbor = (x + dx, y + dy)
                            if neighbor in coordinates and neighbor not in visited:
                                visited.add(neighbor)
                                queue.append(neighbor)
            rows.append(
                {
                    "tile_m": tile_m,
                    "cutoff": cutoff,
                    "all_tiles": int(len(tiles)),
                    "selected_tiles": int(len(selected)),
                    "connected_components": int(components),
                    "selected_sources": int(len(selected_sources)),
                    "source_overlap_vs_1km_top10": (
                        intersection / min(len(base_sources), len(selected_sources))
                    ),
                    "source_jaccard_vs_1km_top10": intersection / union,
                }
            )
    return pd.DataFrame(rows)


def connected_zones(tiles: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    selected = tiles.loc[
        exact_top_mask(tiles.score_submitted_reference, REFERENCE_CUTOFF)
    ].copy()
    coordinates = {(int(r.tile_x), int(r.tile_y)) for r in selected.itertuples()}
    components: list[list[tuple[int, int]]] = []
    visited: set[tuple[int, int]] = set()
    for start in sorted(coordinates):
        if start in visited:
            continue
        queue: deque[tuple[int, int]] = deque([start])
        visited.add(start)
        component: list[tuple[int, int]] = []
        while queue:
            x, y = queue.popleft()
            component.append((x, y))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    neighbor = (x + dx, y + dy)
                    if neighbor in coordinates and neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
        components.append(component)

    rows: list[dict[str, object]] = []
    for zone_id, component in enumerate(components, start=1):
        keep = {(x, y) for x, y in component}
        sub = selected.loc[
            [(int(r.tile_x), int(r.tile_y)) in keep for r in selected.itertuples()]
        ]
        rows.append(
            {
                "zone_id": f"C{zone_id:02d}",
                "tile_count": int(len(sub)),
                "source_count": int(sub.source_count.sum()),
                "lon": float(np.average(sub.lon, weights=sub.source_count)),
                "lat": float(np.average(sub.lat, weights=sub.source_count)),
                "mean_score": float(sub.score_submitted_reference.mean()),
                "sum_score": float(sub.score_submitted_reference.sum()),
                "mean_heat": float(np.average(sub.may_sep_lst_mean, weights=sub.source_count)),
                "mean_support_reach": float(
                    np.average(sub.support_reach_mean, weights=sub.source_count)
                ),
            }
        )
    zones = pd.DataFrame(rows)
    zones["rank_by_mean"] = zones.mean_score.rank(method="first", ascending=False).astype(int)
    zones["rank_by_sum"] = zones.sum_score.rank(method="first", ascending=False).astype(int)
    mean_top = set(zones.nsmallest(min(10, len(zones)), "rank_by_mean").zone_id)
    sum_top = set(zones.nsmallest(min(10, len(zones)), "rank_by_sum").zone_id)
    comparison = {
        "connected_zone_count": int(len(zones)),
        "rank_spearman": float(spearmanr(zones.rank_by_mean, zones.rank_by_sum).statistic),
        "top10_intersection": int(len(mean_top & sum_top)),
        "top10_jaccard": float(len(mean_top & sum_top) / len(mean_top | sum_top)),
        "recommended_ranking": "mean_score",
        "reason": (
            "Mean score ranks priority intensity; sum score is explicitly extent-sensitive "
            "and mechanically rewards larger connected components."
        ),
    }
    return zones.sort_values("rank_by_mean"), comparison


def legacy_share_audit() -> dict[str, object]:
    if not LEGACY_ZONE_PATH.exists():
        return {"available": False}
    zones = pd.read_csv(LEGACY_ZONE_PATH)
    share = zones.spillover_share.to_numpy(dtype=float)
    return {
        "available": True,
        "zones": int(len(zones)),
        "minimum": float(np.min(share)),
        "maximum": float(np.max(share)),
        "mean": float(np.mean(share)),
        "sd": float(np.std(share, ddof=1)),
        "coefficient_of_variation": float(np.std(share, ddof=1) / np.mean(share)),
        "identity": (
            "neighbor / (N * submitted_direct_per_0p1 + neighbor), where neighbor is "
            "the constant-coefficient fan-out sum"
        ),
        "disposition": (
            "Retire as an empirical finding. It is a scenario identity based on two "
            "noncommensurate, noncausal inputs and does not drive the submitted ranking."
        ),
    }


def component_diagnostics(source: pd.DataFrame, tiles_by_scale: dict[int, pd.DataFrame]) -> dict[str, object]:
    source_corr = source[["support_reach", "eligible_receiver_count", "legacy_scaled_fanout"]].corr()
    by_scale: dict[str, object] = {}
    for scale, tiles in tiles_by_scale.items():
        by_scale[str(scale)] = {
            "tiles": int(len(tiles)),
            "sources_per_tile": finite_summary(tiles.source_count.to_numpy()),
            "pearson_reach_receiver_count": float(
                tiles.support_reach_mean.corr(tiles.eligible_receiver_count_mean)
            ),
            "pearson_reach_log_density": float(
                tiles.support_reach_mean.corr(np.log1p(tiles.source_count))
            ),
            "pearson_heat_reach": float(
                tiles.may_sep_lst_mean.corr(tiles.support_reach_mean)
            ),
        }
    return {
        "source_support_reach": finite_summary(source.support_reach.to_numpy()),
        "source_receiver_count": finite_summary(source.eligible_receiver_count.to_numpy()),
        "pixel_pearson_reach_receiver_count": float(
            source_corr.loc["support_reach", "eligible_receiver_count"]
        ),
        "pixel_pearson_reach_legacy_scaled_fanout": float(
            source_corr.loc["support_reach", "legacy_scaled_fanout"]
        ),
        "meaning": (
            "Support reach is the dimensionless sum of a source's normalized inverse-"
            "distance weights across eligible receiver exposure equations. Multiplying it "
            "by the legacy common coefficient and 0.1 changes units but not ranks."
        ),
        "by_tile_scale": by_scale,
    }


def plot_audit(
    source: pd.DataFrame, sensitivity: pd.DataFrame, stability: pd.DataFrame,
    component_diag: dict[str, object], out_path: Path,
) -> None:
    variant_order = list(SCORE_VARIANTS)
    short = {
        "submitted_reference": "Reference", "no_density": "No density",
        "heat_heavy": "Heat-heavy", "no_reach": "No reach",
        "heat_only": "Heat only", "equal_components": "Equal thirds",
    }
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.2), constrained_layout=True)

    ax = axes[0, 0]
    hb = ax.hexbin(
        source.eligible_receiver_count, source.support_reach,
        gridsize=32, mincnt=1, cmap="viridis",
    )
    fig.colorbar(hb, ax=ax, label="Historical support pixels per bin")
    r = component_diag["pixel_pearson_reach_receiver_count"]
    ax.set_title(f"A. Reach is receiver geometry (Pearson r={r:.3f})")
    ax.set_xlabel("Eligible receiver count")
    ax.set_ylabel("Dimensionless support reach")

    ax = axes[0, 1]
    pivot = sensitivity.pivot(
        index="variant", columns="tile_m", values="source_rank_rho_vs_1km_reference"
    ).reindex(variant_order)
    image = ax.imshow(pivot.to_numpy(), vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), [f"{x/1000:g} km" for x in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), [short[x] for x in pivot.index])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.iloc[i, j]:.2f}", ha="center", va="center",
                    color="white" if pivot.iloc[i, j] > 0.62 else "black", fontsize=9)
    fig.colorbar(image, ax=ax, label="Source-level Spearman rank correlation")
    ax.set_title("B. Ranking sensitivity to weights and tile scale")

    ax = axes[1, 0]
    x = np.arange(len(variant_order))
    width = 0.24
    for idx, scale in enumerate(TILE_SCALES):
        data = sensitivity.loc[sensitivity.tile_m == scale].set_index("variant").loc[variant_order]
        ax.bar(x + (idx - 1) * width, data.top10_overlap_coefficient, width,
               label=f"{scale/1000:g} km")
    ax.axhline(0.8, color="0.45", lw=1, ls="--")
    ax.set_xticks(x, [short[v] for v in variant_order], rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Overlap with within-scale reference top 10%")
    ax.set_title("C. Selected-set sensitivity")
    ax.legend(frameon=False, ncol=3)

    ax = axes[1, 1]
    plot_order = stability.sort_values("selection_frequency")
    scatter = ax.scatter(
        plot_order.lon, plot_order.lat, c=plot_order.selection_frequency,
        s=3.5, cmap="magma_r", vmin=0, vmax=1, linewidths=0, rasterized=True,
    )
    fig.colorbar(scatter, ax=ax, label="Selection frequency across 54 scenarios")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("D. Scenario stability of historical support pixels")
    ax.set_aspect("equal", adjustable="box")

    fig.suptitle(
        "Retrospective thermal-support sensitivity (not a causal or new-site ranking)",
        fontsize=14,
    )
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def latex_escape(text: str) -> str:
    return text.replace("_", r"\_").replace("%", r"\%")


def write_latex(
    universe: dict[str, object], ndvi_audit: dict[str, object],
    sensitivity: pd.DataFrame, zones: pd.DataFrame, zone_comparison: dict[str, object],
    stability: pd.DataFrame, component_diag: dict[str, object],
    scale_cutoff: pd.DataFrame, path: Path,
) -> None:
    reference = sensitivity.loc[sensitivity.tile_m == REFERENCE_SCALE].copy()
    labels = {
        "submitted_reference": "Reference",
        "no_density": "No density",
        "heat_heavy": "Heat-heavy",
        "no_reach": "No reach",
        "heat_only": "Heat only",
        "equal_components": "Equal thirds",
    }
    class_counts = stability.stability_class.value_counts()
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Interpretation of the historical-support mapping inputs}",
        r"\label{tab:wp8-input-audit}",
        r"\begin{tabular}{p{4.2cm}p{7.8cm}}",
        r"\toprule",
        r"Item & Interpretation \\",
        r"\midrule",
        f"Centered-clock source universe & {universe['submitted_full_window_pixels']:,} historically sustained pixels with complete support; {universe['submitted_estimating_pixels']:,} enter the centered-clock benchmark estimator. \\\\",
        f"Trailing-clock source universe & {universe['preferred_full_window_pixels']:,} historical trailing-three-month sustained-run pixels; {universe['preferred_estimating_pixels']:,} enter the preferred matched description. These are not genuinely new candidate sites. \\\\",
        f"Coefficient-scaled reach & Common coefficient times dimensionless receiver-support reach; pixel-level reach versus receiver count $r={component_diag['pixel_pearson_reach_receiver_count']:.3f}$. It does not map spatially varying cooling efficiency. \\\\",
        f"NDVI-ratio arithmetic & $|{-ndvi_audit['submitted_beta_k0_abs_degC']:.3f}|/{ndvi_audit['submitted_reported_mean_smoothed_ndvi_jump']:.3f}\\times 0.1={ndvi_audit['submitted_converted_degC_per_0p1_ndvi']:.3f}$\\,\\degC{{}} per $+0.1$ NDVI. This ratio is not an identified linear dose response. \\\\",
        r"Own + neighbor total & Not identified: the binary direct trajectory and contemporaneous receiver association have different exposures and identification status; additivity and interactions are not identified. \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\caption{One-kilometer score sensitivity relative to the reference scenario}",
        r"\label{tab:wp8-score-sensitivity}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Scenario & Heat & Reach & Density & Rank $\rho$ & Tile overlap & Zone-footprint Jaccard \\",
        r"\midrule",
    ]
    for row in reference.itertuples():
        lines.append(
            f"{labels[row.variant]} & {row.w_heat:.2f} & {row.w_reach:.2f} & "
            f"{row.w_density:.2f} & {row.tile_rank_rho_vs_within_scale_reference:.3f} & "
            f"{100*row.top10_overlap_coefficient:.1f}\\% & "
            f"{100*row.top10_zone_source_jaccard:.1f}\\% \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
            r"\begin{table}[ht]",
            r"\centering",
            r"\footnotesize",
            r"\caption{Scale and selection-cutoff sensitivity for the reference score}",
            r"\label{tab:wp8-scale-cutoff}",
            r"\begin{tabular}{rrrrrr}",
            r"\toprule",
            r"Tile scale & Top share & Selected tiles & Components & Selected sources & Source Jaccard \\",
            r"\midrule",
        ]
    )
    for row in scale_cutoff.itertuples():
        lines.append(
            f"{row.tile_m/1000:g} km & {100*row.cutoff:.0f}\\% & {row.selected_tiles} & "
            f"{row.connected_components} & {row.selected_sources:,} & "
            f"{100*row.source_jaccard_vs_1km_top10:.1f}\\% \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\parbox{0.94\linewidth}{\scriptsize Notes: Source Jaccard similarity is measured against the one-kilometer, top-10\% reference selection. Because tile boundaries and the number of components change with scale, source-footprint similarity is more reproducible than comparing arbitrary zone labels.}",
            r"\end{table}",
            "",
            r"\begin{table}[ht]",
            r"\centering",
            r"\footnotesize",
            r"\caption{Connected-zone ranking under mean and sum aggregation}",
            r"\label{tab:wp8-zone-ranking}",
            r"\begin{tabular}{lrrrrrr}",
            r"\toprule",
            r"Zone & Tiles & Sources & Mean score & Sum score & Mean rank & Sum rank \\",
            r"\midrule",
        ]
    )
    for row in zones.nsmallest(min(10, len(zones)), "rank_by_mean").itertuples():
        lines.append(
            f"{latex_escape(row.zone_id)} & {row.tile_count} & {row.source_count:,} & "
            f"{row.mean_score:.3f} & {row.sum_score:.3f} & {row.rank_by_mean} & {row.rank_by_sum} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\parbox{0.94\linewidth}{\scriptsize Notes: The same selected connected components are ranked two ways. Mean score is the priority-intensity ordering; sum score is an extent-sensitive diagnostic. Their all-zone rank correlation is "
            + f"{zone_comparison['rank_spearman']:.3f}, and {zone_comparison['top10_intersection']} zones appear in both top-ten sets."
            + r"}",
            r"\end{table}",
            "",
            r"\noindent\textit{Scenario-stability classes.} Across three tile scales, six score specifications, and three selection cutoffs (54 scenarios), the historical support pixels are classified as "
            + ", ".join(
                f"{display}: {int(class_counts.get(name, 0)):,}"
                for name, display in [
                    ("stable_high", "stable high"),
                    ("conditional_high", "conditional high"),
                    ("sensitive", "sensitive"),
                    ("rarely_selected", "rarely selected"),
                    ("never_selected", "never selected"),
                ]
            )
            + ". These are specification-stability classes, not statistical confidence intervals or causal-effect uncertainty.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def write_markdown(
    report: dict[str, object], sensitivity: pd.DataFrame, zones: pd.DataFrame,
    scale_cutoff: pd.DataFrame, path: Path,
) -> None:
    u = report["candidate_universe"]
    c = report["component_diagnostics"]
    n = report["ndvi_jump_and_legacy_conversion"]
    z = report["zone_mean_vs_sum"]
    s = report["scenario_stability"]
    one_km = sensitivity.loc[sensitivity.tile_m == 1000]
    lines = [
        "# WP8 fan-out and planning-output audit",
        "",
        "## Decision",
        "",
        "The submitted map cannot be retained as an estimated total-cooling or new-site "
        "ranking. It is rebuilt as a retrospective, scenario-tested thermal-support map of "
        "historical sustained-greening pixels. The legacy fan-out coefficient is removed; "
        "the remaining dimensionless term is labeled receiver-support reach. No direct and "
        "neighbor quantities are added.",
        "",
        "## Candidate-universe reconciliation",
        "",
        f"- Ever-green risk set: {u['ever_green_risk_pixels']:,} pixels.",
        f"- Submitted sustained timing: {u['submitted_timed_sustained_pixels']:,} timed, "
        f"{u['submitted_full_window_pixels']:,} with full support, and "
        f"{u['submitted_estimating_pixels']:,} in the submitted direct estimator.",
        f"- Revised trailing timing: {u['preferred_timed_sustained_pixels']:,} timed, "
        f"{u['preferred_full_window_pixels']:,} with full support, and "
        f"{u['preferred_estimating_pixels']:,} in the preferred matched description.",
        f"- Full-support overlap: {u['supported_universe_intersection']:,}; submitted only "
        f"{u['submitted_only_supported']:,}; revised only {u['preferred_only_supported']:,}.",
        "",
        "The full-support set supplies geographic coverage for a historical support audit; "
        "the smaller matched set supplies the direct event-time comparison. Neither set is "
        "a citywide inventory of feasible, not-yet-green planting locations.",
        "",
        "## What fan-out contains",
        "",
        f"Pixel-level support reach correlates {c['pixel_pearson_reach_receiver_count']:.3f} "
        "with eligible receiver count and 1.000 with the legacy coefficient-scaled fan-out. "
        "The old coefficient is common across space, so it changes units and sign convention "
        "but cannot change ranks. Spatial variation is receiver availability and normalized "
        "inverse-distance geometry, not heterogeneous biophysical cooling efficiency.",
        "",
        "## The submitted 0.95 arithmetic",
        "",
        f"The submitted calculation is |{n['submitted_beta_k0_abs_degC']:.6f}| / "
        f"{n['submitted_reported_mean_smoothed_ndvi_jump']:.6f} × 0.1 = "
        f"{n['submitted_converted_degC_per_0p1_ndvi']:.6f} °C per +0.1 NDVI. "
        "The calculation is reproducible, but the binary event design does not identify a "
        "linear NDVI dose response. The conversion is therefore retired as an empirical "
        "coefficient and retained only to reconcile the submitted table.",
        "",
        "## One-kilometer weight sensitivity",
        "",
        "| Scenario | Rank rho | Top-10% tile overlap | Top-zone source Jaccard | Tile Jaccard |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in one_km.itertuples():
        lines.append(
            f"| {row.label} | {row.tile_rank_rho_vs_within_scale_reference:.3f} | "
            f"{row.top10_overlap_coefficient:.3f} | "
            f"{row.top10_zone_source_jaccard:.3f} | "
            f"{row.top10_jaccard:.3f} |"
        )
    lines.extend(
        [
            "",
            "Zone identities change when a score changes. The top-zone metric therefore "
            "compares the historical source pixels contained in the ten highest-mean "
            "connected components, rather than treating arbitrary zone labels as fixed.",
            "",
            "## Tile-scale and cutoff sensitivity",
            "",
            "| Tile scale | Top share | Selected tiles | Components | Selected sources | Source Jaccard vs 1 km/top 10% |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in scale_cutoff.itertuples():
        lines.append(
            f"| {row.tile_m/1000:g} km | {100*row.cutoff:.0f}% | {row.selected_tiles} | "
            f"{row.connected_components} | {row.selected_sources:,} | "
            f"{row.source_jaccard_vs_1km_top10:.3f} |"
        )
    lines.extend(
        [
            "",
            "The full score audit is in `wp8_rank_sensitivity.csv`; source-level "
            "selection over all 54 combinations is in `wp8_source_scenario_stability.csv`.",
            "",
            "## Mean versus sum",
            "",
            f"The {z['connected_zone_count']} reference connected components have mean- "
            f"versus sum-rank Spearman rho {z['rank_spearman']:.3f}; "
            f"{z['top10_intersection']} zones overlap between the two top-ten sets. Sum "
            "mechanically rewards spatial extent. Mean score is retained as the priority-"
            "intensity order; sum remains an explicitly extent-sensitive diagnostic.",
            "",
            "## Scenario stability",
            "",
            f"Across 54 defensible combinations, selection-frequency classes are: {s['class_counts']}. "
            "These classes quantify specification uncertainty, not sampling intervals or "
            "uncertainty in causal cooling effects.",
            "",
            "## Scientific and planning boundary",
            "",
            "- The 33–36% neighbor share is retired as a finding. It is a constructed "
            "identity from the old common direct conversion and coefficient-scaled geometry.",
            "- The analysis does not support direct-plus-neighbor additivity or estimate "
            "interactions.",
            "- The maps can identify historical corridors where heat burden and established "
            "greening support coincide; they cannot say where Abu Dhabi should plant next.",
            "- Actual planning validation is unavailable locally. Water demand, maintenance, "
            "land feasibility, human exposure, vulnerability, and equity must be added before "
            "municipal investment use.",
            "",
            "## Top connected zones by mean score",
            "",
            "| Zone | Tiles | Sources | Mean score | Sum score | Sum rank |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in zones.nsmallest(min(10, len(zones)), "rank_by_mean").itertuples():
        lines.append(
            f"| {row.zone_id} | {row.tile_count} | {row.source_count:,} | "
            f"{row.mean_score:.3f} | {row.sum_score:.3f} | {row.rank_by_sum} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    REVISION_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSION_GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    print("[WP8] Loading revised historical support universe...")
    source, universe = load_source_universe()
    source = attach_heat(source)
    source = add_projected_coordinates(source)

    print("[WP8] Auditing the submitted NDVI conversion...")
    ndvi_audit, jump_detail = ndvi_jump_audit()

    print("[WP8] Building scale and score grid...")
    tiles_by_scale: dict[int, pd.DataFrame] = {}
    mapping_by_scale: dict[int, pd.DataFrame] = {}
    for scale in TILE_SCALES:
        tiles_by_scale[scale], mapping_by_scale[scale] = build_tiles(source, scale)
    sensitivity, stability, scenario_long = ranking_sensitivity(
        tiles_by_scale, source, mapping_by_scale
    )
    scale_cutoff = scale_cutoff_sensitivity(tiles_by_scale, mapping_by_scale)
    zones, zone_comparison = connected_zones(tiles_by_scale[REFERENCE_SCALE])
    component_diag = component_diagnostics(source, tiles_by_scale)
    share_audit = legacy_share_audit()

    class_counts = {
        key: int(value)
        for key, value in stability.stability_class.value_counts().sort_index().items()
    }
    scenario_stability = {
        "scenario_count": int(stability.scenario_count.iloc[0]),
        "dimensions": {
            "tile_scales_m": list(TILE_SCALES),
            "score_variants": list(SCORE_VARIANTS),
            "selection_cutoffs": list(CUTOFFS),
        },
        "class_definition": {
            "stable_high": "selected in at least 75% of scenarios",
            "conditional_high": "selected in 50% to <75%",
            "sensitive": "selected in 25% to <50%",
            "rarely_selected": "selected in >0% to <25%",
            "never_selected": "never selected",
        },
        "class_counts": class_counts,
        "interpretation": (
            "Specification stability, not a causal confidence interval. The grid varies "
            "normative weights, modifiable areal units, and selection thresholds."
        ),
    }

    output_paths = {
        "report_json": str(REVISION_REPORT_DIR / "wp8_planning_audit.json"),
        "report_markdown": str(REVISION_REPORT_DIR / "wp8_planning_audit.md"),
        "source_support_csv": str(REVISION_REPORT_DIR / "wp8_historical_source_support.csv"),
        "tile_scores_csv": str(REVISION_REPORT_DIR / "wp8_tile_scores.csv"),
        "rank_sensitivity_csv": str(REVISION_REPORT_DIR / "wp8_rank_sensitivity.csv"),
        "scale_cutoff_sensitivity_csv": str(
            REVISION_REPORT_DIR / "wp8_scale_cutoff_sensitivity.csv"
        ),
        "scenario_stability_csv": str(REVISION_REPORT_DIR / "wp8_source_scenario_stability.csv"),
        "scenario_long_csv": str(REVISION_REPORT_DIR / "wp8_source_scenario_grid.csv"),
        "zone_comparison_csv": str(REVISION_REPORT_DIR / "wp8_zone_rank_comparison.csv"),
        "ndvi_jump_csv": str(REVISION_REPORT_DIR / "wp8_ndvi_jump_distribution.csv"),
        "figure": str(FIGS_DIR / "wp8_planning_audit.png"),
        "generated_tex": str(SUBMISSION_GENERATED_DIR / "wp8_planning_summary.tex"),
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "work_package": "WP8: fan-out and planning-output audit",
        "decision": (
            "Replace the submitted causal total-cooling/new-site ranking with a "
            "retrospective, scenario-tested thermal-support audit of historically "
            "established sustained greening."
        ),
        "candidate_universe": universe,
        "component_diagnostics": component_diag,
        "ndvi_jump_and_legacy_conversion": ndvi_audit,
        "score_variants": SCORE_VARIANTS,
        "rank_sensitivity_summary": {
            "minimum_source_rank_rho_vs_1km_reference": float(
                sensitivity.source_rank_rho_vs_1km_reference.min()
            ),
            "minimum_within_scale_top10_overlap": float(
                sensitivity.top10_overlap_coefficient.min()
            ),
            "one_km_no_density": sensitivity.loc[
                (sensitivity.tile_m == 1000) & (sensitivity.variant == "no_density")
            ].iloc[0].to_dict(),
            "one_km_no_reach": sensitivity.loc[
                (sensitivity.tile_m == 1000) & (sensitivity.variant == "no_reach")
            ].iloc[0].to_dict(),
        },
        "scale_cutoff_sensitivity": scale_cutoff.to_dict(orient="records"),
        "zone_mean_vs_sum": zone_comparison,
        "legacy_neighbor_share": share_audit,
        "scenario_stability": scenario_stability,
        "interpretation_boundaries": {
            "causal_total_cooling": False,
            "new_site_ranking": False,
            "actual_planning_validation": False,
            "water_costs_included": False,
            "population_exposure_or_equity_included": False,
            "recommended_use": (
                "Retrospective screening of where hot conditions and historical evidence "
                "of sustained greening support coincide, followed by external feasibility, "
                "water, exposure, vulnerability, equity, and field validation."
            ),
        },
        "artifacts": output_paths,
    }

    source.to_csv(output_paths["source_support_csv"], index=False)
    pd.concat(tiles_by_scale.values(), ignore_index=True).to_csv(
        output_paths["tile_scores_csv"], index=False
    )
    sensitivity.to_csv(output_paths["rank_sensitivity_csv"], index=False)
    scale_cutoff.to_csv(output_paths["scale_cutoff_sensitivity_csv"], index=False)
    stability.to_csv(output_paths["scenario_stability_csv"], index=False)
    scenario_long.to_csv(output_paths["scenario_long_csv"], index=False)
    zones.to_csv(output_paths["zone_comparison_csv"], index=False)
    jump_detail.to_csv(output_paths["ndvi_jump_csv"], index=False)
    Path(output_paths["report_json"]).write_text(json.dumps(report, indent=2) + "\n")
    write_markdown(
        report, sensitivity, zones, scale_cutoff, Path(output_paths["report_markdown"])
    )
    write_latex(
        universe, ndvi_audit, sensitivity, zones, zone_comparison, stability,
        component_diag, scale_cutoff, Path(output_paths["generated_tex"]),
    )
    plot_audit(source, sensitivity, stability, component_diag, Path(output_paths["figure"]))

    print(f"[WP8] Historical support pixels: {len(source):,}")
    print(f"[WP8] Scenarios per source: {scenario_stability['scenario_count']}")
    print(f"[WP8] One-km tiles: {len(tiles_by_scale[1000]):,}")
    print(f"[WP8] Report: {output_paths['report_json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
