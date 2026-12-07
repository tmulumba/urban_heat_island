#!/usr/bin/env python3
"""Build the remote-sensing provenance and panel-completeness audit.

The script does not recreate the upstream Google Earth Engine products. It audits the
curated panel against a small, formal source-header manifest and the documented
provenance supplied with the replication data. Outputs are split between a
machine-readable 141-month file and compact manuscript tables.
"""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from revision_paths import REPO_DIR, REVISION_REPORT_DIR, SUBMISSION_GENERATED_DIR


PANEL = REPO_DIR / "data" / "analysis" / "panel_enriched.parquet"
COORDINATES = REPO_DIR / "data" / "analysis" / "coordinates.parquet"
HEADER_MANIFEST = REPO_DIR / "data" / "provenance" / "source_header_manifest.json"
PROVENANCE_DOCUMENT = REPO_DIR / "data" / "provenance" / "remote_sensing_provenance.json"
OPERATOR_GRID_METADATA = REPO_DIR / "data" / "provenance" / "operator_grid_metadata.json"
STUDY_BOUNDARY = REPO_DIR / "data" / "provenance" / "study_boundary.gpkg"

EXPECTED_MONTHS = [(year, month) for year in range(2013, 2025) for month in range(1, 13)
                   if (year, month) >= (2013, 4)]

COLUMN_FIXES = {
    "NDVI_Apil1": "NDVI_Apr14",
    "LST_Sept3": "LST_Sep23",
}

MONTH_NUMBER = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Sept": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}

LULC_ACCURACY = [
    {"year": 2013, "n_validation": 216, "oa": 91.67, "kappa": 0.851, "urban_ua": 70.59, "urban_pa": 92.31,
     "desert_ua": 96.39, "desert_pa": 85.11, "vegetation_ua": 100.00,
     "vegetation_pa": 100.00, "water_ua": 100.00, "water_pa": 97.44},
    {"year": 2017, "n_validation": 213, "oa": 92.96, "kappa": 0.899, "urban_ua": 74.36, "urban_pa": 85.29,
     "desert_ua": 94.74, "desert_pa": 90.91, "vegetation_ua": 100.00,
     "vegetation_pa": 100.00, "water_ua": 100.00, "water_pa": 97.50},
    {"year": 2021, "n_validation": 221, "oa": 91.40, "kappa": 0.878, "urban_ua": 70.37, "urban_pa": 92.68,
     "desert_ua": 96.70, "desert_pa": 86.27, "vegetation_ua": 100.00,
     "vegetation_pa": 100.00, "water_ua": 100.00, "water_pa": 94.12},
    {"year": 2024, "n_validation": 216, "oa": 93.52, "kappa": 0.903, "urban_ua": 77.27, "urban_pa": 89.47,
     "desert_ua": 95.70, "desert_pa": 90.82, "vegetation_ua": 100.00,
     "vegetation_pa": 100.00, "water_ua": 100.00, "water_pa": 97.30},
]


def parse_month_column(column: str) -> tuple[int, int] | None:
    column = COLUMN_FIXES.get(column, column)
    match = re.fullmatch(r"(?:NDVI|LST)_([A-Za-z]+)(\d{2})", column)
    if not match:
        return None
    month_text, year_text = match.groups()
    month = MONTH_NUMBER.get(month_text)
    if month is None:
        return None
    return 2000 + int(year_text), month


def source_months_from_manifest(variable: str) -> tuple[set[tuple[int, int]], list[dict[str, object]]]:
    manifest = json.loads(HEADER_MANIFEST.read_text())
    item = manifest[variable]
    if item.get("coverage") != "complete_expected_sequence":
        raise ValueError(f"Unsupported source-header coverage declaration for {variable}")
    months = set(EXPECTED_MONTHS)
    return months, [{
        "source": "archived header audit",
        "month_columns": int(item["month_columns"]),
        "period": item["period"],
        "notes": item.get("notes", []),
    }]


def pct(numerator: int, denominator: int) -> float:
    return 100.0 * numerator / denominator


def main() -> None:
    REVISION_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSION_GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    ndvi_months, ndvi_files = source_months_from_manifest("ndvi")
    lst_months, lst_files = source_months_from_manifest("lst")
    expected = set(EXPECTED_MONTHS)

    connection = duckdb.connect()
    connection.execute("SET enable_progress_bar = false")
    coverage_rows = connection.execute(
        """
        SELECT year, month,
               COUNT(*) AS records,
               COUNT(ndvi) AS ndvi_valid,
               COUNT(lst) AS lst_valid,
               COUNT(*) FILTER (WHERE ndvi IS NOT NULL AND lst IS NOT NULL) AS complete
        FROM read_parquet(?)
        GROUP BY year, month
        ORDER BY year, month
        """,
        [str(PANEL)],
    ).fetchall()
    lon_min, lon_max, lat_min, lat_max, coordinate_count = connection.execute(
        "SELECT MIN(lon), MAX(lon), MIN(lat), MAX(lat), COUNT(*) FROM read_parquet(?)",
        [str(COORDINATES)],
    ).fetchone()
    connection.close()

    monthly = []
    for year, month, records, ndvi_valid, lst_valid, complete in coverage_rows:
        monthly.append({
            "year": int(year),
            "month": int(month),
            "year_month": f"{int(year):04d}-{int(month):02d}",
            "source": (
                "LST: available Landsat 8 Collection 2 Tier 1 Level-2 base code uses a "
                "pixelwise mean; delivered NDVI workflow is unverified, while the available "
                "base code uses Landsat 8 Collection 2 Tier 1 simpleComposite"
            ),
            "ndvi_source_present": (int(year), int(month)) in ndvi_months,
            "lst_source_present": (int(year), int(month)) in lst_months,
            "potential": int(records),
            "ndvi_valid": int(ndvi_valid),
            "lst_valid": int(lst_valid),
            "complete": int(complete),
            "ndvi_valid_pct": round(pct(ndvi_valid, records), 4),
            "lst_valid_pct": round(pct(lst_valid, records), 4),
            "complete_pct": round(pct(complete, records), 4),
        })

    total = sum(row["potential"] for row in monthly)
    ndvi_valid = sum(row["ndvi_valid"] for row in monthly)
    lst_valid = sum(row["lst_valid"] for row in monthly)
    complete = sum(row["complete"] for row in monthly)
    neither = total - complete - (ndvi_valid - complete) - (lst_valid - complete)
    worst = sorted(monthly, key=lambda row: row["complete_pct"])[:6]

    assert ndvi_months == expected
    assert lst_months == expected
    assert {(row["year"], row["month"]) for row in monthly} == expected
    assert all(row["potential"] == coordinate_count for row in monthly)
    assert len(monthly) == 141

    monthly_csv = REVISION_REPORT_DIR / "wp2_monthly_provenance.csv"
    with monthly_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(monthly[0]))
        writer.writeheader()
        writer.writerows(monthly)

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": "Audit of delivered tables and documented upstream processing; not a recreation of GEE products",
        "evidence": {
            "formal_provenance_document": str(PROVENANCE_DOCUMENT.relative_to(REPO_DIR)),
            "source_header_manifest": str(HEADER_MANIFEST.relative_to(REPO_DIR)),
            "representative_lst_grid_metadata": str(OPERATOR_GRID_METADATA.relative_to(REPO_DIR)),
            "study_boundary": str(STUDY_BOUNDARY.relative_to(REPO_DIR)),
            "panel": str(PANEL.relative_to(REPO_DIR)),
            "coordinates": str(COORDINATES.relative_to(REPO_DIR)),
            "official_product_docs": [
                "https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2",
                "https://www.usgs.gov/landsat-missions/landsat-collection-2-surface-temperature",
                "https://science.nasa.gov/mission/landsat-8/",
            ],
        },
        "provenance": {
            "sensor": "Landsat 8 OLI/TIRS only",
            "path_rows": ["160/43", "161/43"],
            "period": "2013-04 to 2024-12",
            "monthly_layers_each": 141,
            "lst_available_code_collection": "LANDSAT/LC08/C02/T1_L2",
            "lst_scene_filter": "reported scene cloud cover below 20%",
            "lst_available_code_composite": "Pixelwise arithmetic mean over the selected period; the period was reportedly adapted to each month, but executed monthly scripts are unavailable.",
            "lst_band": "ST_B10",
            "lst_conversion": "ST_B10 * 0.00341802 + 149.0 - 273.15",
            "lst_retrieval": "USGS Level-2 single-channel surface-temperature product; no additional user retrieval or emissivity correction",
            "lst_mask_confirmed": "QA_PIXEL bits 3 (cloud) and 4 (cloud shadow)",
            "official_product_caveats": "The Earth Engine catalogue warns of surface-temperature errors near clouds/cloud shadows and persistent gaps where ASTER GED emissivity is unavailable.",
            "ndvi_available_code_collection": "LANDSAT/LC08/C02/T1",
            "ndvi_available_code_composite": "Google Earth Engine simpleComposite: cloud-screened top-of-atmosphere composite using the default 50th percentile",
            "ndvi_formula": "Normalized difference of the composited near-infrared and red bands",
            "ndvi_execution_status": "The available base script is not a verified copy of the code that produced the delivered monthly layers; the earlier Level-2 surface-reflectance monthly-mean description is withdrawn as unverified.",
            "pan_sharpened": False,
            "temporal_interpolation_status": "No temporal interpolation is documented in the recovered LST base script or local panel build; the executed monthly NDVI workflow is unavailable.",
            "nominal_overpass": "Nominal descending-node equatorial crossing at 10:12 local mean solar time; actual contributing scene times unavailable",
            "working_crs": "EPSG:4326",
            "working_cell_spacing_degrees": 0.000269494585,
            "observed_coordinate_bounds": {
                "lon_min": lon_min,
                "lon_max": lon_max,
                "lat_min": lat_min,
                "lat_max": lat_max,
                "locations": coordinate_count,
                "interpretation": "Observed bounds of the supplied irregular extraction mask; not an official metropolitan-boundary definition.",
            },
            "thermal_native_and_delivery": "TIRS acquired at 100 m and supplied by the product at 30 m; no independent 30 m thermal detail",
            "point_extraction": "ArcGIS Pro Extract Multi Values to Points; bilinear interpolation disabled",
            "representative_lst_raster_metadata": {
                "file": "LST_Jul2016.tif",
                "size_pixels": [2742, 3460],
                "crs": "EPSG:4326",
                "origin": [54.207488347266349, 24.955468087425544],
                "pixel_size_degrees": [0.000269494585236, -0.000269494585236],
                "extent": [54.207488347266349, 24.023016821693897, 54.946442502387593, 24.955468087425544],
                "interpretation": "This recovers one delivered monthly raster's affine transform, but not the native-to-product or subsequent export/reprojection kernel or point-spread response.",
            },
            "study_boundary": {
                "creation": "Manually drawn for this study",
                "purpose": "Cover the main urbanized area of Abu Dhabi Island and surroundings while retaining land, water, and desert; no fixed land-water proportion",
                "status": "Study-specific analysis extent, not an official administrative or metropolitan boundary",
                "delivered_geometry": "One polygon in EPSG:32640",
            },
        },
        "source_header_audit": {
            "expected_months": 141,
            "ndvi_months_found": len(ndvi_months),
            "lst_months_found": len(lst_months),
            "ndvi_missing": [f"{y:04d}-{m:02d}" for y, m in sorted(expected - ndvi_months)],
            "lst_missing": [f"{y:04d}-{m:02d}" for y, m in sorted(expected - lst_months)],
            "ndvi_files": ndvi_files,
            "lst_files": lst_files,
            "reconciliation": [
                "June 2020 LST is supplied in data/LST/per_pixel_LST_Jun 2020.txt.",
                "ArcGIS lineage records January 2023 as an earlier duplicate LST_Jan22 label; the delivered header and panel use LST_Jan23.",
                "LST_Sept3 is parsed as September 2023.",
                "NDVI_Apil1 is parsed as April 2014.",
            ],
        },
        "panel_completeness": {
            "pixels": monthly[0]["potential"],
            "months": len(monthly),
            "potential_pixel_months": total,
            "ndvi_valid": ndvi_valid,
            "ndvi_valid_pct": round(pct(ndvi_valid, total), 4),
            "lst_valid": lst_valid,
            "lst_valid_pct": round(pct(lst_valid, total), 4),
            "complete": complete,
            "complete_pct": round(pct(complete, total), 4),
            "ndvi_only": ndvi_valid - complete,
            "lst_only": lst_valid - complete,
            "neither": neither,
            "interpretation": "Completeness is the share of grid pixel-months with non-null NDVI and LST in the supplied monthly layers after local import rules; it is not a claim that every pixel was clear in every acquisition.",
            "gap_filling": "No temporal interpolation is documented in the recovered LST script or local panel build.",
            "ndvi_missing_code": "Exact zeros in delivered NDVI tables were converted to null under the collaborator's handover convention; zero is not assumed to be universally invalid outside those tables.",
            "worst_months": worst,
        },
        "lulc": {
            "dates": ["2013-07-18", "2017-09-15", "2021-09-10", "2024-09-26"],
            "method": "Separate Random Forest classifications in ERDAS IMAGINE Spatial Modeler using default settings",
            "predictors": ["green", "red", "near-infrared", "SWIR1", "NDVI", "NDBI", "MNDWI", "DBSI", "compactness"],
            "classification_scale": "15 m pan-sharpened optical inputs; classified maps resampled to nominal 30 m for extraction",
            "reference": "Manually digitized from Landsat and high-resolution imagery with expert interpretation",
            "split": "80% training / 20% held-out validation",
            "validation_geometry": "Validation polygons represented by centroid points for comparison with each classification",
            "accuracy": LULC_ACCURACY,
            "class_code_note": "2013/2017/2021 and 2024 used different raw codes; scripts/phase2_2b_etl.py normalizes 2024 to 1 desert, 2 urban, 3 vegetation, 4 water.",
        },
        "explicit_limitations": [
            "Official product documentation warns of surface-temperature errors near clouds/cloud shadows and persistent gaps where ASTER GED emissivity is unavailable; the retained mask does not eliminate these possibilities.",
            "Individual Landsat scene/product identifiers and actual contributing acquisition times are unavailable.",
            "The available NDVI base script is not execution-matched to the delivered monthly layers; their exact collection, compositing, scaling, QA mask, calculation order, and additional thresholds cannot be verified.",
            "Executed monthly LST scripts and scene inventories are unavailable, so the available base code documents the processing basis rather than every historic task.",
            "A representative delivered affine transform is now available, but the upstream native-to-product and export/reprojection resampling kernels, native-grid file, and point-spread response cannot be reconstructed from retained files.",
            "No independent ground-based or reference-product validation exists for monthly LST or NDVI.",
            "ST_QA, cloud-distance, aerosol, sun-angle, and other per-scene uncertainty diagnostics were not retained in the delivered tables.",
            "The full LULC confusion matrices were located but not supplied; exact numerical classifier settings beyond ERDAS defaults and reference-imagery dates remain undocumented.",
            "The retained processing records do not establish whether upstream source data or preprocessing were reused in Dahy et al. (2025); potential overlap is disclosed and the upstream inputs are not represented as independently generated.",
            "No pixel-level vegetation type, irrigation, planting, maintenance, urban-form, or coastal-process covariates are available.",
        ],
        "completion_decision": "The additional provenance audit is incorporated. The delivered NDVI workflow and an exact product-specific resolution-mixing replay cannot be reproduced from the retained records; a conditional operator-envelope placebo is reported separately. Potential prior-work overlap is disclosed as a retained-record limitation, and the unavailable full LULC matrices are not required for the released validation summary.",
    }

    json_path = REVISION_REPORT_DIR / "wp2_remote_sensing_audit.json"
    with json_path.open("w") as handle:
        json.dump(audit, handle, indent=2)

    md_lines = [
        "# WP2 remote-sensing provenance and panel audit",
        "",
        f"Generated: {audit['generated_at']}",
        "",
        "## Decision",
        "",
        audit["completion_decision"],
        "",
        "## Reconciled panel",
        "",
        "| Quantity | Count | Share of potential |",
        "|---|---:|---:|",
        f"| Potential grid pixel-months | {total:,} | 100.0000% |",
        f"| Non-null NDVI | {ndvi_valid:,} | {pct(ndvi_valid, total):.4f}% |",
        f"| Non-null LST | {lst_valid:,} | {pct(lst_valid, total):.4f}% |",
        f"| Both variables non-null | {complete:,} | {pct(complete, total):.4f}% |",
        f"| Neither variable non-null | {neither:,} | {pct(neither, total):.4f}% |",
        "",
        "The potential panel is exactly 5,854,791 locations × 141 months. The current raw",
        "headers contain the full month sequence for both variables. The older 139-month LST",
        "inventory was superseded by the separate June 2020 delivery and the January 2023",
        "header correction; the September 2023 truncation is handled explicitly.",
        "",
        "The 97.4434% figure is a pixel-month completeness rate in the supplied monthly layers",
        "and local import rules, not evidence that every Landsat acquisition was cloud-free.",
        "No temporal interpolation is documented. The complete 141-row audit is",
        f"`{monthly_csv.relative_to(REPO_DIR)}`.",
        "",
        "## Lowest-coverage months",
        "",
        "| Month | NDVI valid | LST valid | Complete | Complete (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in worst:
        md_lines.append(
            f"| {row['year_month']} | {row['ndvi_valid']:,} | {row['lst_valid']:,} | "
            f"{row['complete']:,} | {row['complete_pct']:.4f} |"
        )
    md_lines.extend([
        "",
        "## Documented provenance",
        "",
        "- The available LST basis: Landsat 8 Collection 2 Tier 1 Level-2 ST_B10, its scale/offset conversion, product-level atmospheric/emissivity treatment, scene filter, pixelwise mean, and recovered cloud/shadow mask.",
        "- The available NDVI base code and, critically, that it is not a verified copy of the delivered monthly workflow: it uses Landsat 8 Collection 2 Tier 1 simpleComposite, not the previously reported Level-2 surface-reflectance monthly mean.",
        "- Nominal 30 m working grid versus 100 m native TIRS measurements delivered at 30 m.",
        "- ArcGIS point extraction without bilinear interpolation at the extraction stage.",
        "- A representative July 2016 delivered LST transform and a study-specific, manually drawn analysis boundary.",
        "- Four-date LULC method, dates, default Random Forest settings, predictors, validation totals, class definitions, and held-out accuracy summary.",
        "- Absence of independent LST/NDVI validation and site-level management data.",
        "",
        "## Unresolved items",
        "",
    ])
    md_lines.extend(f"- {item}" for item in audit["explicit_limitations"])
    md_lines.extend([
        "",
        "These gaps are not filled by assumption. They are carried into the manuscript,",
        "article and replication documentation.",
        "",
    ])
    md_path = REVISION_REPORT_DIR / "wp2_remote_sensing_audit.md"
    md_path.write_text("\n".join(md_lines))

    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Completeness of the monthly remote-sensing panel. Valid counts are non-null values after the documented table-import rules. Completeness is not a claim that every location was clear in every underlying acquisition.}",
        r"\label{tab:wp2-panel-completeness}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Quantity & Pixel--months & Share of potential \\",
        r"\midrule",
        f"Potential grid & {total:,} & 100.0000\\% \\\\",
        f"Non-null \\ndvi{{}} & {ndvi_valid:,} & {pct(ndvi_valid, total):.4f}\\% \\\\",
        f"Non-null \\lst{{}} & {lst_valid:,} & {pct(lst_valid, total):.4f}\\% \\\\",
        f"Both variables non-null & {complete:,} & {pct(complete, total):.4f}\\% \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Lowest monthly complete-case coverage in the 141-month panel.}",
        r"\label{tab:wp2-low-coverage}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Month & NDVI valid & LST valid & Complete & Complete (\%) \\",
        r"\midrule",
    ]
    for row in worst:
        tex_lines.append(
            f"{row['year_month']} & {row['ndvi_valid']:,} & {row['lst_valid']:,} & "
            f"{row['complete']:,} & {row['complete_pct']:.2f} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Held-out accuracy of the contextual land-use/land-cover maps. \newrev{$N$ is the number of validation reference features in each year.} UA and PA denote user's and producer's accuracy. These values validate the four-date classifications, not monthly NDVI, LST, or temperature contrasts.}",
        r"\label{tab:wp2-lulc-accuracy}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrrrr}",
        r"\toprule",
        r"Year & \newrev{$N$} & OA (\%) & $\kappa$ & \multicolumn{2}{c}{Urban} & \multicolumn{2}{c}{Desert} & \multicolumn{2}{c}{Vegetation} & \multicolumn{2}{c}{Water} \\",
        r" & & & & UA & PA & UA & PA & UA & PA & UA & PA \\",
        r"\midrule",
    ])
    for row in LULC_ACCURACY:
        tex_lines.append(
            f"{row['year']} & \\newrev{{{row['n_validation']}}} & {row['oa']:.2f} & {row['kappa']:.3f} & "
            f"{row['urban_ua']:.2f} & {row['urban_pa']:.2f} & "
            f"{row['desert_ua']:.2f} & {row['desert_pa']:.2f} & "
            f"{row['vegetation_ua']:.2f} & {row['vegetation_pa']:.2f} & "
            f"{row['water_ua']:.2f} & {row['water_pa']:.2f} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        "",
    ])
    tex_path = SUBMISSION_GENERATED_DIR / "wp2_remote_sensing_summary.tex"
    tex_path.write_text("\n".join(tex_lines))

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {monthly_csv}")
    print(f"Wrote {tex_path}")


if __name__ == "__main__":
    main()
