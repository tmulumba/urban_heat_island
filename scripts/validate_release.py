#!/usr/bin/env python3
"""Validate the clean code package and, optionally, its companion data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REQUIRED_CODE = (
    "README.md",
    "LICENSE",
    "CITATION.cff",
    "environment.yml",
    "config/pipeline_commands.txt",
    "docs/REPRODUCIBILITY.md",
    "docs/DATA_ACCESS.md",
)

FORBIDDEN_TEXT = (
    "/" + "Users/",
    "reviewer" + "_comments",
    "REVISION" + "_WORKFLOW",
    "Basam" + "_Reply",
    "Basam" + "_add.txt",
    "response" + "_to_reviewers",
    "reviewer" + "_comment",
    "re" + "opened",
    "pending_" + "wp2_" + "basam",
    "WP2/" + "Basam",
)

EXPECTED_DATA = {
    "data/analysis/panel_enriched.parquet": (
        825_525_531,
        {"pixel_id", "year", "month", "ndvi", "lst", "month_of_year", "season", "year_month", "lon", "lat"},
    ),
    "data/analysis/coordinates.parquet": (
        5_854_791,
        {"pixel_id", "lon", "lat"},
    ),
    "data/context/lulc_all.parquet": (
        23_419_164,
        {"pixel_id", "year", "month", "lulc"},
    ),
}

REQUIRED_PROVENANCE_JSON = (
    "data/provenance/operator_grid_metadata.json",
    "data/provenance/remote_sensing_provenance.json",
    "data/provenance/source_header_manifest.json",
)

REQUIRED_BOUNDARY = "data/provenance/study_boundary.gpkg"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--require-data", action="store_true")
    parser.add_argument("--results-root", type=Path)
    return parser.parse_args()


def iter_text_files(root: Path):
    allowed = {".py", ".md", ".txt", ".yml", ".yaml", ".cff", ".json", ".csv"}
    for path in root.rglob("*"):
        if not path.is_file() or ".git" in path.parts or "__pycache__" in path.parts:
            continue
        if path.relative_to(root).parts[0] == "reports":
            continue
        if path.suffix.lower() in allowed or path.name in {"LICENSE", ".gitignore"}:
            yield path


def validate_code(root: Path) -> list[str]:
    errors: list[str] = []
    for relative in REQUIRED_CODE:
        if not (root / relative).is_file():
            errors.append(f"missing required code file: {relative}")

    for path in root.rglob("*"):
        relative_parts = path.relative_to(root).parts
        if relative_parts and relative_parts[0] in {"reports", "data"}:
            continue
        if path.is_file() and ".git" not in path.parts and path.stat().st_size >= 100 * 1024 * 1024:
            errors.append(f"GitHub-incompatible file (>=100 MiB): {path.relative_to(root)}")

    for path in iter_text_files(root):
        text = path.read_text(errors="replace")
        for token in FORBIDDEN_TEXT:
            if token in text:
                errors.append(f"forbidden release token {token!r} in {path.relative_to(root)}")

    commands = root / "config" / "pipeline_commands.txt"
    if commands.exists():
        for line_number, line in enumerate(commands.read_text().splitlines(), 1):
            command = line.strip()
            if not command or command.startswith("#"):
                continue
            parts = command.split()
            if len(parts) < 2 or parts[0] != "python":
                errors.append(f"unexpected pipeline command at line {line_number}: {command}")
                continue
            script = root / parts[1]
            if not script.is_file():
                errors.append(f"pipeline references missing script at line {line_number}: {parts[1]}")
    return errors


def validate_data(root: Path) -> list[str]:
    import sqlite3

    import pyarrow.parquet as pq

    errors: list[str] = []
    for relative, (rows, columns) in EXPECTED_DATA.items():
        path = root / relative
        if not path.is_file():
            errors.append(f"missing companion data file: {relative}")
            continue
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows != rows:
            errors.append(
                f"unexpected row count for {relative}: {parquet.metadata.num_rows:,} != {rows:,}"
            )
        actual = set(parquet.schema.names)
        if not columns.issubset(actual):
            errors.append(f"missing columns in {relative}: {sorted(columns - actual)}")

    for relative in REQUIRED_PROVENANCE_JSON:
        path = root / relative
        if not path.is_file():
            errors.append(f"missing provenance input: {relative}")
            continue
        try:
            json.loads(path.read_text())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"invalid provenance JSON in {relative}: {exc}")

    boundary = root / REQUIRED_BOUNDARY
    if not boundary.is_file():
        errors.append(f"missing provenance input: {REQUIRED_BOUNDARY}")
    else:
        try:
            with sqlite3.connect(f"file:{boundary}?mode=ro", uri=True) as connection:
                integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
                feature_layers = connection.execute(
                    "SELECT COUNT(*) FROM gpkg_contents WHERE data_type = 'features'"
                ).fetchone()[0]
            if integrity != "ok":
                errors.append(f"GeoPackage integrity check failed for {REQUIRED_BOUNDARY}")
            if feature_layers < 1:
                errors.append(f"no feature layer found in {REQUIRED_BOUNDARY}")
        except sqlite3.DatabaseError as exc:
            errors.append(f"invalid GeoPackage in {REQUIRED_BOUNDARY}: {exc}")
    return errors


def validate_results(root: Path) -> list[str]:
    errors: list[str] = []
    expected = (
        "urban_climate_revision/wp4_estimand_audit.json",
        "urban_climate_revision/wp5_seasonal_group_time.json",
        "urban_climate_revision/wp6_receiver_spatial_audit.json",
        "urban_climate_revision/wp7_untreated_neighbor_audit.json",
        "urban_climate_revision/wp8_planning_audit.json",
    )
    for relative in expected:
        path = root / relative
        if not path.is_file():
            errors.append(f"missing expected result: {relative}")
            continue
        try:
            json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            errors.append(f"invalid JSON in {relative}: {exc}")
    return errors


def main() -> int:
    args = parse_args()
    root = args.code_root.resolve()
    errors = validate_code(root)
    if args.require_data:
        errors.extend(validate_data(root))
    if args.results_root:
        errors.extend(validate_results(args.results_root.resolve()))
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print("Release validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
