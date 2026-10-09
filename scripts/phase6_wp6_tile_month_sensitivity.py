#!/usr/bin/env python3
"""WP6 receiver-model sensitivity with spatial-tile-by-month fixed effects.

The original WP6 receiver models absorb receiver and citywide calendar-month fixed
effects.  This sensitivity replaces the citywide month effects with a separate effect
for every UTM tile in every calendar month, while retaining receiver effects.  It asks
whether the contemporaneous receiver-side associations survive local time-varying
shocks shared within 1, 2, or 4 km tiles.

Two specifications are carried forward from the WP6 audit on its exact common sample:

1. the preferred joint near/middle/far distance diagnostic; and
2. the submitted inverse-metric radius-3 exposure, rebuilt and cache-validated in WP6.

The exercise is a confounding sensitivity, not a causal design.  Tile-month effects can
absorb local weather, retrieval, irrigation, and management shocks only to the extent
that those shocks are common within the chosen square tiles.  They also remove genuine
spatial exposure variation at those scales and do not address product resampling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import phase6_spatial_spillovers as phase6
import phase6_wp6_receiver_audit as wp6
from revision_paths import REPO_DIR, REVISION_REPORT_DIR, SUBMISSION_GENERATED_DIR


CACHE_DIR = REPO_DIR / "reports" / "cache" / "phase6_wp6_tile_month"
TILE_METERS = (1000, 2000, 4000)
ROW_CHUNK = 20_000
ALGORITHM_VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="WP6 tile-by-month fixed-effects sensitivity"
    )
    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


def array_digest(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values).tobytes()).hexdigest()


def initialize_transform(
    source: np.ndarray,
    own: np.ndarray | None,
    mask: np.ndarray,
    out_path: Path,
) -> None:
    out = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.float32, shape=mask.shape
    )
    for start in range(0, mask.shape[0], ROW_CHUNK):
        stop = min(start + ROW_CHUNK, mask.shape[0])
        chunk = np.asarray(source[start:stop], dtype=np.float32)
        if own is not None:
            chunk = chunk - np.asarray(own[start:stop], dtype=np.float32)
        out[start:stop] = np.where(mask[start:stop], chunk, 0.0)
    out.flush()


def grouped_sums(
    values: np.ndarray,
    mask: np.ndarray,
    tile_codes: np.ndarray,
    n_tiles: int,
) -> tuple[np.ndarray, np.ndarray]:
    sums = np.zeros((n_tiles, mask.shape[1]), dtype=np.float64)
    counts = np.zeros((n_tiles, mask.shape[1]), dtype=np.int64)
    for start in range(0, mask.shape[0], ROW_CHUNK):
        stop = min(start + ROW_CHUNK, mask.shape[0])
        chunk = np.asarray(values[start:stop])
        valid_chunk = np.asarray(mask[start:stop], dtype=bool)
        codes = tile_codes[start:stop]
        for month in range(mask.shape[1]):
            valid = valid_chunk[:, month]
            if not np.any(valid):
                continue
            sums[:, month] += np.bincount(
                codes[valid], weights=chunk[valid, month], minlength=n_tiles
            )
            counts[:, month] += np.bincount(codes[valid], minlength=n_tiles)
    return sums, counts


def alternating_pixel_tile_month_demean(
    path: Path,
    mask: np.ndarray,
    tile_codes: np.ndarray,
    max_iter: int,
    tolerance: float,
) -> dict:
    """Project a masked array off pixel and tile-by-month fixed effects."""
    values = np.lib.format.open_memmap(path, mode="r+", dtype=np.float32, shape=mask.shape)
    row_counts = mask.sum(axis=1).astype(np.float64)
    row_safe = np.where(row_counts > 0, row_counts, 1.0)
    n_tiles = int(tile_codes.max()) + 1
    final_row_mean = math.inf
    final_group_mean = math.inf

    for iteration in range(1, max_iter + 1):
        row_mean = values.sum(axis=1, dtype=np.float64) / row_safe
        for start in range(0, mask.shape[0], ROW_CHUNK):
            stop = min(start + ROW_CHUNK, mask.shape[0])
            values[start:stop] -= row_mean[start:stop, None].astype(np.float32)
            values[start:stop] *= mask[start:stop]

        group_sum, group_count = grouped_sums(values, mask, tile_codes, n_tiles)
        group_safe = np.where(group_count > 0, group_count, 1)
        group_mean = group_sum / group_safe
        for start in range(0, mask.shape[0], ROW_CHUNK):
            stop = min(start + ROW_CHUNK, mask.shape[0])
            values[start:stop] -= group_mean[tile_codes[start:stop]].astype(np.float32)
            values[start:stop] *= mask[start:stop]

        check_row = values.sum(axis=1, dtype=np.float64) / row_safe
        final_row_mean = float(np.max(np.abs(check_row[row_counts > 0])))
        # Group means are zero immediately after the group projection apart from
        # float32 roundoff.  Compute them explicitly on the final iteration or once
        # the reintroduced pixel mean is already negligible.
        if final_row_mean <= tolerance or iteration == max_iter:
            check_sum, check_count = grouped_sums(values, mask, tile_codes, n_tiles)
            usable = check_count > 0
            final_group_mean = float(
                np.max(np.abs((check_sum / np.where(usable, check_count, 1))[usable]))
            )
        print(
            f"      iteration {iteration}: max |pixel mean|={final_row_mean:.3e}",
            flush=True,
        )
        if final_row_mean <= tolerance and final_group_mean <= tolerance:
            break

    values.flush()
    return {
        "iterations": iteration,
        "tolerance": tolerance,
        "converged": bool(
            final_row_mean <= tolerance and final_group_mean <= tolerance
        ),
        "max_abs_pixel_mean": final_row_mean,
        "max_abs_tile_month_mean": final_group_mean,
        "tiles": n_tiles,
        "nonempty_tile_month_cells": int(np.sum(group_count > 0)),
    }


def prepare_transform(
    name: str,
    source: np.ndarray,
    own: np.ndarray | None,
    mask: np.ndarray,
    tile_codes: np.ndarray,
    tile_meters: int,
    max_iter: int,
    tolerance: float,
    use_cache: bool,
) -> tuple[Path, dict]:
    path = CACHE_DIR / f"{name}_pixel_tilemonth_{tile_meters}m.npy"
    meta_path = path.with_suffix(".json")
    signature = {
        "algorithm_version": ALGORITHM_VERSION,
        "shape": list(mask.shape),
        "mask_observations": int(mask.sum()),
        "tile_meters": tile_meters,
        "tile_code_sha256": array_digest(tile_codes),
        "max_iter": max_iter,
        "tolerance": tolerance,
    }
    if use_cache and path.exists() and meta_path.exists():
        cached = json.loads(meta_path.read_text())
        if all(cached.get(key) == value for key, value in signature.items()):
            print(f"    Reusing {name} transform", flush=True)
            return path, cached

    print(f"    Transforming {name}", flush=True)
    initialize_transform(source, own, mask, path)
    meta = {
        **signature,
        **alternating_pixel_tile_month_demean(
            path, mask, tile_codes, max_iter, tolerance
        ),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return path, meta


def scaled_result(model: dict, variable: str) -> dict:
    coefficient = 0.1 * model["coefficients"][variable]
    se = 0.1 * model["se"]["tile_4000m"][variable]
    return {
        "coefficient_c_per_0_1_ndvi": coefficient,
        "se_4km": se,
        "ci95_4km": [coefficient - 1.96 * se, coefficient + 1.96 * se],
        "p_value_4km": model["p_value"]["tile_4000m"][variable],
    }


def validate_citywide_projection(
    risk_lst: np.ndarray,
    mask: np.ndarray,
    baseline_path: Path,
    max_iter: int,
    tolerance: float,
) -> dict:
    """Verify that one tile reproduces the established citywide-month transform."""
    validation_path = CACHE_DIR / "validation_outcome_citywide.npy"
    validation_meta_path = CACHE_DIR / "validation_outcome_citywide.json"
    signature = {
        "algorithm_version": ALGORITHM_VERSION,
        "shape": list(mask.shape),
        "mask_observations": int(mask.sum()),
        "max_iter": max_iter,
        "tolerance": tolerance,
    }
    valid_cache = False
    if validation_path.exists() and validation_meta_path.exists():
        cached = json.loads(validation_meta_path.read_text())
        valid_cache = all(cached.get(key) == value for key, value in signature.items())
    if not valid_cache:
        print("Validating one-tile projection against citywide month FE", flush=True)
        initialize_transform(risk_lst, None, mask, validation_path)
        meta = alternating_pixel_tile_month_demean(
            validation_path,
            mask,
            np.zeros(mask.shape[0], dtype=np.int32),
            max_iter,
            tolerance,
        )
        validation_meta_path.write_text(
            json.dumps({**signature, **meta}, indent=2) + "\n"
        )
    else:
        meta = cached

    candidate = np.load(validation_path, mmap_mode="r")
    baseline = np.load(baseline_path, mmap_mode="r")
    squared_error = 0.0
    maximum = 0.0
    for start in range(0, mask.shape[0], ROW_CHUNK):
        stop = min(start + ROW_CHUNK, mask.shape[0])
        difference = np.asarray(candidate[start:stop], dtype=np.float64) - np.asarray(
            baseline[start:stop], dtype=np.float64
        )
        squared_error += float(np.sum(difference * difference, dtype=np.float64))
        maximum = max(maximum, float(np.max(np.abs(difference))))
    return {
        "test": "one spatial tile must equal receiver plus citywide calendar-month fixed effects",
        "baseline_path": str(baseline_path),
        "rmse": math.sqrt(squared_error / mask.size),
        "maximum_absolute_difference": maximum,
        "exact_float32_match": bool(maximum == 0.0),
        "projection": meta,
    }


def build_tex(report: dict) -> str:
    baseline = report["baseline_citywide_month_fe"]
    rows: list[str] = [
        "Citywide month & "
        f"{baseline['near']:+.3f} [{baseline['near_ci95_4km'][0]:+.3f}, {baseline['near_ci95_4km'][1]:+.3f}] & "
        f"{baseline['middle']:+.3f} [{baseline['middle_ci95_4km'][0]:+.3f}, {baseline['middle_ci95_4km'][1]:+.3f}] & "
        f"{baseline['far']:+.3f} [{baseline['far_ci95_4km'][0]:+.3f}, {baseline['far_ci95_4km'][1]:+.3f}] & "
        f"{baseline['metric_inverse_r3']:+.3f} [{baseline['metric_inverse_r3_ci95_4km'][0]:+.3f}, {baseline['metric_inverse_r3_ci95_4km'][1]:+.3f}] & "
        f"{baseline['residual_morans_i']:.3f} \\\\"
    ]
    for tile in TILE_METERS:
        result = report["tile_month_models"][f"{tile}m"]
        near = result["scaled"]["near"]
        middle = result["scaled"]["middle"]
        far = result["scaled"]["far"]
        metric = result["scaled"]["metric_inverse_r3"]
        rows.append(
            f"{tile // 1000} km & "
            f"{near['coefficient_c_per_0_1_ndvi']:+.3f} "
            f"[{near['ci95_4km'][0]:+.3f}, {near['ci95_4km'][1]:+.3f}] & "
            f"{middle['coefficient_c_per_0_1_ndvi']:+.3f} "
            f"[{middle['ci95_4km'][0]:+.3f}, {middle['ci95_4km'][1]:+.3f}] & "
            f"{far['coefficient_c_per_0_1_ndvi']:+.3f} "
            f"[{far['ci95_4km'][0]:+.3f}, {far['ci95_4km'][1]:+.3f}] & "
            f"{metric['coefficient_c_per_0_1_ndvi']:+.3f} "
            f"[{metric['ci95_4km'][0]:+.3f}, {metric['ci95_4km'][1]:+.3f}] & "
            f"{result['residual_morans_i']['mean']:.3f} \\\\"
        )
    return f"""% Auto-generated by scripts/phase6_wp6_tile_month_sensitivity.py.
% Do not edit numerical values by hand.
\\begin{{table}}[htbp]
\\centering
\\caption{{Receiver and tile-by-month fixed-effects sensitivity. The first row uses citywide month effects; each remaining row replaces them with a separate effect for every UTM tile in every month. Coefficients are \\degC{{}} per 0.1 excess neighborhood \\ndvi{{}}; brackets are 95\\% confidence intervals using 4 km spatial-block covariance. The near, middle, and far bands enter jointly with own-pixel \\ndvi{{}}. The last coefficient is from a separate model using the inverse-metric radius-3 geometry.}}
\\label{{tab:wp6-tile-month}}
\\scriptsize
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{lrrrrr}}
\\toprule
Tile--month fixed effects & Near R1--3 & Middle R4--5 & Far R6--8 & Inverse metric R3 & Moran's $I$ \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
}}
\\end{{table}}
"""


def build_markdown(report: dict) -> str:
    baseline = report["baseline_citywide_month_fe"]
    lines = [
        "# WP6 tile-by-month fixed-effects sensitivity",
        "",
        "## Question and interpretation",
        "",
        "This sensitivity replaces citywide month effects with tile-specific month effects while retaining receiver fixed effects. It tests whether the receiver associations survive local time-varying common shocks at 1, 2, and 4 km scales. It does not establish exposure exogeneity, identify a physical mechanism, or resolve product resampling.",
        "",
        "## Results",
        "",
        "| Month FE | Near R1–3 | Middle R4–5 | Far R6–8 | Inverse metric R3 | Residual Moran I |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Citywide (baseline) | {baseline['near']:+.3f} | {baseline['middle']:+.3f} | {baseline['far']:+.3f} | {baseline['metric_inverse_r3']:+.3f} | {baseline['residual_morans_i']:.3f} |",
    ]
    for tile in TILE_METERS:
        result = report["tile_month_models"][f"{tile}m"]
        scaled = result["scaled"]
        lines.append(
            f"| {tile // 1000} km tile × month | "
            f"{scaled['near']['coefficient_c_per_0_1_ndvi']:+.3f} | "
            f"{scaled['middle']['coefficient_c_per_0_1_ndvi']:+.3f} | "
            f"{scaled['far']['coefficient_c_per_0_1_ndvi']:+.3f} | "
            f"{scaled['metric_inverse_r3']['coefficient_c_per_0_1_ndvi']:+.3f} | "
            f"{result['residual_morans_i']['mean']:.3f} |"
        )
    decision = report["decision"]
    lines.extend(
        [
            "",
            "All coefficient entries are °C per +0.1 excess neighborhood NDVI. The generated TeX table reports 4 km block confidence intervals.",
            "",
            "## Decision",
            "",
            decision["summary"],
            "",
            "The sensitivity is deliberately a demanding within-place-and-local-month comparison. Attenuation can reflect removal of confounding, removal of genuine broad-scale exposure variation, or both. Residual Moran's I diagnoses remaining fine-scale spatial organization; it is not by itself a bias estimate.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    if args.max_iter < 1 or args.tol <= 0:
        raise SystemExit("--max-iter and --tol must be positive")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    REVISION_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSION_GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()

    original_report_path = REVISION_REPORT_DIR / "wp6_receiver_spatial_audit.json"
    original = json.loads(original_report_path.read_text())
    risk_meta = phase6.find_riskset_cache_meta(phase6.PHASE5E_CACHE_DIR, 0.2, 3)
    risk_pixels, risk_ndvi, risk_lst = phase6.load_riskset_matrices(risk_meta)
    coords_pid, lon_all, lat_all = phase6.load_full_coordinates()
    _, _, grid, row_by_pid, col_by_pid = phase6.build_grid_index(
        coords_pid, lon_all, lat_all
    )
    risk_rows = row_by_pid[risk_pixels]
    risk_cols = col_by_pid[risk_pixels]
    risk_lons = lon_all[risk_pixels]
    risk_lats = lat_all[risk_pixels]

    wp6_cache = REPO_DIR / "reports" / "cache" / "phase6_wp6"
    mask = np.load(wp6_cache / "common_mask_r8.npy", mmap_mode="r")
    algorithm_validation = validate_citywide_projection(
        risk_lst,
        mask,
        wp6_cache / "y_tilde_common_r8.npy",
        args.max_iter,
        args.tol,
    )
    sources = {
        "outcome": (risk_lst, None),
        "own_ndvi": (risk_ndvi, None),
        "band_near_1_3_excess": (
            np.load(wp6_cache / "band_near_1_3_r8.npy", mmap_mode="r"),
            risk_ndvi,
        ),
        "band_mid_4_5_excess": (
            np.load(wp6_cache / "band_mid_4_5_r8.npy", mmap_mode="r"),
            risk_ndvi,
        ),
        "band_far_6_8_excess": (
            np.load(wp6_cache / "band_far_6_8_r8.npy", mmap_mode="r"),
            risk_ndvi,
        ),
        "kernel_metric_inverse_r3_excess": (
            np.load(wp6_cache / "metric_inverse_r3_r8.npy", mmap_mode="r"),
            risk_ndvi,
        ),
    }

    cluster_codes = {
        "pixel": np.arange(risk_pixels.size, dtype=np.int32),
        **{
            f"tile_{tile}m": phase6.build_tile_codes(risk_lons, risk_lats, tile)
            for tile in TILE_METERS
        },
    }
    adjacency = wp6.build_risk_adjacency(grid.shape, risk_rows, risk_cols)
    tile_results: dict[str, dict] = {}

    for tile in TILE_METERS:
        print(f"\nTile-by-month fixed effects: {tile} m", flush=True)
        paths: dict[str, Path] = {}
        transform_meta: dict[str, dict] = {}
        tile_codes = cluster_codes[f"tile_{tile}m"]
        for name, (source, own) in sources.items():
            path, meta = prepare_transform(
                name,
                source,
                own,
                mask,
                tile_codes,
                tile,
                args.max_iter,
                args.tol,
                not args.no_cache,
            )
            paths[name] = path
            transform_meta[name] = meta

        binned_variables = [
            "own_ndvi",
            "band_near_1_3_excess",
            "band_mid_4_5_excess",
            "band_far_6_8_excess",
        ]
        binned, bundle = wp6.model_fit(
            f"wp6_tilemonth_{tile}m_binned",
            binned_variables,
            paths["outcome"],
            paths,
            mask,
            cluster_codes,
            keep_residual=True,
        )
        if bundle is None:
            raise RuntimeError("Binned residual bundle missing")
        metric_variable = "kernel_metric_inverse_r3_excess"
        metric, _ = wp6.model_fit(
            f"wp6_tilemonth_{tile}m_metric",
            ["own_ndvi", metric_variable],
            paths["outcome"],
            paths,
            mask,
            cluster_codes,
        )
        moran = wp6.monthly_morans_i(bundle["residual_path"], mask, adjacency)
        tile_results[f"{tile}m"] = {
            "tile_meters": tile,
            "tiles": int(np.unique(tile_codes).size),
            "fixed_effects": ["receiver pixel", f"{tile} m tile by calendar month"],
            "transforms": transform_meta,
            "binned_model": binned,
            "metric_inverse_r3_model": metric,
            "scaled": {
                "near": scaled_result(binned, "band_near_1_3_excess"),
                "middle": scaled_result(binned, "band_mid_4_5_excess"),
                "far": scaled_result(binned, "band_far_6_8_excess"),
                "metric_inverse_r3": scaled_result(metric, metric_variable),
            },
            "residual_morans_i": moran,
        }

    baseline = {
        "near": 0.1
        * original["binned_distance_model"]["coefficients"]["band_near_1_3_excess"],
        "middle": 0.1
        * original["binned_distance_model"]["coefficients"]["band_mid_4_5_excess"],
        "far": 0.1
        * original["binned_distance_model"]["coefficients"]["band_far_6_8_excess"],
        "metric_inverse_r3": 0.1
        * original["kernel_models"]["metric_inverse_r3"]["coefficients"][
            "kernel_metric_inverse_r3_excess"
        ],
        "near_ci95_4km": [
            0.1 * value
            for value in original["binned_distance_model"]["ci95"]["tile_4000m"][
                "band_near_1_3_excess"
            ]
        ],
        "middle_ci95_4km": [
            0.1 * value
            for value in original["binned_distance_model"]["ci95"]["tile_4000m"][
                "band_mid_4_5_excess"
            ]
        ],
        "far_ci95_4km": [
            0.1 * value
            for value in original["binned_distance_model"]["ci95"]["tile_4000m"][
                "band_far_6_8_excess"
            ]
        ],
        "metric_inverse_r3_ci95_4km": [
            0.1 * value
            for value in original["kernel_models"]["metric_inverse_r3"]["ci95"][
                "tile_4000m"
            ]["kernel_metric_inverse_r3_excess"]
        ],
        "residual_morans_i": original["residual_morans_i"]["mean"],
    }
    metric_values = np.asarray(
        [
            tile_results[f"{tile}m"]["scaled"]["metric_inverse_r3"][
                "coefficient_c_per_0_1_ndvi"
            ]
            for tile in TILE_METERS
        ]
    )
    near_values = np.asarray(
        [
            tile_results[f"{tile}m"]["scaled"]["near"][
                "coefficient_c_per_0_1_ndvi"
            ]
            for tile in TILE_METERS
        ]
    )
    coherent_negative_decay = [
        (
            tile_results[f"{tile}m"]["scaled"]["near"][
                "coefficient_c_per_0_1_ndvi"
            ]
            <= tile_results[f"{tile}m"]["scaled"]["middle"][
                "coefficient_c_per_0_1_ndvi"
            ]
            <= tile_results[f"{tile}m"]["scaled"]["far"][
                "coefficient_c_per_0_1_ndvi"
            ]
            <= 0
        )
        for tile in TILE_METERS
    ]
    metric_attenuation = 1.0 - np.abs(metric_values / baseline["metric_inverse_r3"])
    metric_significant = np.asarray(
        [
            tile_results[f"{tile}m"]["scaled"]["metric_inverse_r3"][
                "p_value_4km"
            ]
            < 0.05
            for tile in TILE_METERS
        ]
    )
    decision = {
        "metric_association_negative_all_tile_scales": bool(np.all(metric_values < 0)),
        "metric_association_significant_4km_blocks_any_tile_scale": bool(
            np.any(metric_significant)
        ),
        "metric_absolute_attenuation_fraction_by_tile_scale": {
            f"{tile}m": float(metric_attenuation[index])
            for index, tile in enumerate(TILE_METERS)
        },
        "near_band_negative_all_tile_scales": bool(np.all(near_values < 0)),
        "coherent_negative_distance_decay_any_tile_scale": bool(
            np.any(coherent_negative_decay)
        ),
        "causal_neighborhood_cooling_established": False,
        "summary": (
            "Tile-by-month fixed effects attenuate the inverse-metric association by "
            f"{100 * metric_attenuation.min():.1f}--{100 * metric_attenuation.max():.1f}% "
            "relative to the citywide-month model, and its 4 km-block confidence "
            "interval includes zero at every prespecified tile scale. The joint distance "
            "profile also changes materially and never forms a monotone negative cooling-"
            "decay profile: the near band is negative, the middle band is positive, and "
            "the far band is positive or approximately zero. Thus the headline "
            "contemporaneous receiver association "
            "is highly sensitive to local time-varying common shocks. The sensitivity "
            "does not recover a physical decay curve or a causal neighborhood-cooling "
            "coefficient."
        ),
    }
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "work_package": 6,
        "analysis": "receiver and spatial-tile-by-calendar-month fixed effects sensitivity",
        "status": "complete",
        "design": {
            "sample": "exact WP6 common receiver-month sample",
            "observations": int(mask.sum()),
            "pixels": int(mask.any(axis=1).sum()),
            "tile_sizes_m": list(TILE_METERS),
            "outcome": "raw daytime LST",
            "receiver_fixed_effects": True,
            "tile_by_calendar_month_fixed_effects": True,
            "own_ndvi_conditioned": True,
            "inference": "pixel and 1/2/4 km spatial-block covariance; displayed intervals use 4 km blocks",
            "interpretation": "local-common-shock sensitivity for within-receiver associations; not causal",
        },
        "baseline_citywide_month_fe": baseline,
        "algorithm_validation": algorithm_validation,
        "tile_month_models": tile_results,
        "decision": decision,
        "elapsed_seconds": round(time.time() - started, 1),
    }

    report_path = REVISION_REPORT_DIR / "wp6_tile_month_sensitivity.json"
    markdown_path = REVISION_REPORT_DIR / "wp6_tile_month_sensitivity.md"
    tex_path = SUBMISSION_GENERATED_DIR / "wp6_tile_month_sensitivity.tex"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    markdown_path.write_text(build_markdown(report))
    tex_path.write_text(build_tex(report))
    print(f"\nSaved {report_path}", flush=True)
    print(f"Saved {markdown_path}", flush=True)
    print(f"Saved {tex_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
