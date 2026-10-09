#!/usr/bin/env python3
"""Export current revision map inputs as ArcGIS-ready GeoPackages.

The exports correspond to current Figure 10C, Figures 11A-B, and Figure 12D.

Outputs are written to reports/map_layers/.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import pyogrio
from pyproj import Transformer
from shapely import union_all
from shapely.geometry import MultiPolygon, Point, Polygon, box

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import phase6_wp7_untreated_neighbor_audit as wp7


REPO_DIR = Path(__file__).resolve().parent.parent
REVISION_DIR = REPO_DIR / "reports" / "urban_climate_revision"
OUTPUT_DIR = REPO_DIR / "reports" / "map_layers"

WP7_REPORT = REVISION_DIR / "wp7_untreated_neighbor_audit.json"
WP8_SUPPORT = REVISION_DIR / "wp8_historical_source_support.csv"
WP8_TILES = REVISION_DIR / "wp8_tile_scores.csv"
WP8_ZONES = REVISION_DIR / "wp8_zone_rank_comparison.csv"
WP8_STABILITY = REVISION_DIR / "wp8_source_scenario_stability.csv"

FIG10_GPKG = OUTPUT_DIR / "figure10_panel_c_sample_geography.gpkg"
FIG11_GPKG = OUTPUT_DIR / "figure11_thermal_support_geography.gpkg"
FIG12_GPKG = OUTPUT_DIR / "figure12_panel_d_scenario_stability.gpkg"
MANIFEST = OUTPUT_DIR / "manifest.json"

CRS_UTM = "EPSG:32640"
REFERENCE_SCALE_M = 1000
REFERENCE_TOP_SHARE = 0.10


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_feature_layers(path: Path, layers: list[tuple[str, gpd.GeoDataFrame]]) -> None:
    """Write multiple feature layers to a new GeoPackage using GDAL/pyogrio."""
    if path.exists():
        path.unlink()
    for index, (layer_name, frame) in enumerate(layers):
        pyogrio.write_dataframe(
            frame,
            path,
            layer=layer_name,
            driver="GPKG",
            append=index > 0,
            promote_to_multi=False,
        )


def add_attribute_table(
    path: Path, table_name: str, frame: pd.DataFrame, description: str
) -> None:
    """Add a standards-registered nonspatial attribute table to a GeoPackage."""
    connection = sqlite3.connect(path)
    try:
        frame.to_sql(table_name, connection, if_exists="replace", index=False)
        connection.execute("DELETE FROM gpkg_contents WHERE table_name = ?", (table_name,))
        connection.execute(
            """
            INSERT INTO gpkg_contents
                (table_name, data_type, identifier, description, last_change)
            VALUES (?, 'attributes', ?, ?, ?)
            """,
            (
                table_name,
                table_name,
                description,
                datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace(
                    "+00:00", "Z"
                ),
            ),
        )
        connection.commit()
    finally:
        connection.close()


def projected_points(frame: pd.DataFrame) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        frame,
        geometry=gpd.points_from_xy(frame.easting_m, frame.northing_m),
        crs=CRS_UTM,
    )


def reconstruct_figure10_map_layers(
    report: dict,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame, dict]:
    """Reconstruct the preferred source and fixed-receiver map sample exactly."""
    meta = wp7.find_riskset_cache_meta(wp7.PHASE5E_CACHE_DIR, 0.2, 3)
    pixel_ids, ndvi, lst = wp7.load_riskset_matrices(meta)
    treatment_time = wp7.load_treatment_times(wp7.TREATMENT_TAG, pixel_ids)
    smoothed = wp7.compute_smoothed_ndvi(ndvi, "trailing_mean", 3)
    above = (smoothed > 0.2) & np.isfinite(smoothed)

    all_pixel_ids, all_lon, all_lat = wp7.load_full_coordinates()
    if not np.array_equal(all_pixel_ids, np.arange(all_pixel_ids.size)):
        raise RuntimeError("Full coordinate table is not indexed contiguously by pixel_id")
    lon_values, lat_values, grid, row_by_pid, col_by_pid = wp7.build_grid_index(
        all_pixel_ids, all_lon, all_lat
    )
    middle_latitude = float((lat_values.min() + lat_values.max()) / 2)
    dx_m = (
        111_320
        * math.cos(math.radians(middle_latitude))
        * float(np.median(np.diff(lon_values)))
    )
    dy_m = 111_320 * float(np.median(np.diff(lat_values)))
    weights, presence = wp7.build_source_receiver_weights(
        grid, row_by_pid, col_by_pid, pixel_ids, 3, dx_m, dy_m
    )
    caches = wp7.outcome_caches(weights, presence, lst, ndvi, treatment_time)

    supported_index = np.flatnonzero(
        (treatment_time >= 12) & (treatment_time <= wp7.T_MONTHS - 25)
    )
    prior_neighbor_count = np.zeros(treatment_time.size, dtype=np.uint8)
    prior_neighbor_count[supported_index] = caches["neighbor_treated"][
        supported_index, treatment_time[supported_index] - 1
    ]
    local_first = (treatment_time >= 0) & (prior_neighbor_count == 0)

    designs, attrition = wp7.make_designs(
        treatment_time,
        local_first,
        caches["fixed_lst"],
        caches["neighbor_treated"],
        above,
        lst,
        ndvi,
        "cem",
        3,
        50,
    )
    source_index = np.unique(np.concatenate([design.treated for design in designs]))
    source_cohort = np.full(treatment_time.size, -1, dtype=np.int32)
    for design in designs:
        source_cohort[design.treated] = design.g

    fixed_receiver = treatment_time < 0
    pairs = presence[source_index].tocoo()
    fixed_pair_receiver = pairs.col[fixed_receiver[pairs.col]]
    receiver_index, receiver_source_links = np.unique(
        fixed_pair_receiver, return_counts=True
    )
    source_fixed_receiver_count = np.asarray(
        presence[source_index] @ fixed_receiver.astype(np.float32)
    ).reshape(-1).astype(np.int32)

    expected = next(
        item
        for item in report["variants"]
        if item["name"] == "trailing_fixed_cem3_min50"
    )
    expected_attrition = expected["attrition"]
    checks = {
        "sources": (len(source_index), 996),
        "fixed_receivers": (len(receiver_index), 20_977),
        "cohorts": (len(designs), int(expected_attrition["cohorts_used"])),
        "unique_controls": (
            int(attrition["unique_controls_used"]),
            int(expected_attrition["unique_controls_used"]),
        ),
    }
    failed = {key: value for key, value in checks.items() if value[0] != value[1]}
    if failed:
        raise RuntimeError(f"Figure 10 map sample reconstruction failed: {failed}")

    risk_lon = all_lon[pixel_ids]
    risk_lat = all_lat[pixel_ids]
    transformer = Transformer.from_crs("EPSG:4326", CRS_UTM, always_xy=True)
    source_e, source_n = transformer.transform(
        risk_lon[source_index], risk_lat[source_index]
    )
    receiver_e, receiver_n = transformer.transform(
        risk_lon[receiver_index], risk_lat[receiver_index]
    )

    source_frame = pd.DataFrame(
        {
            "pixel_id": pixel_ids[source_index].astype(np.int64),
            "source_cohort_index": source_cohort[source_index],
            "source_onset_month": [
                wp7.time_label(int(value)) for value in source_cohort[source_index]
            ],
            "fixed_receiver_count": source_fixed_receiver_count,
            "lon": risk_lon[source_index],
            "lat": risk_lat[source_index],
            "easting_m": np.asarray(source_e, dtype=float),
            "northing_m": np.asarray(source_n, dtype=float),
            "analysis_role": "preferred_source",
        }
    )
    receiver_frame = pd.DataFrame(
        {
            "pixel_id": pixel_ids[receiver_index].astype(np.int64),
            "linked_source_count": receiver_source_links.astype(np.int32),
            "lon": risk_lon[receiver_index],
            "lat": risk_lat[receiver_index],
            "easting_m": np.asarray(receiver_e, dtype=float),
            "northing_m": np.asarray(receiver_n, dtype=float),
            "analysis_role": "fixed_never_sustained_receiver",
        }
    )
    sources = projected_points(source_frame)
    receivers = projected_points(receiver_frame)

    # Reproduce the exact cartographic hexbin used beneath source points in the
    # current Figure 10 geography panel (gridsize=65; all 20,977 receivers).
    figure, axis = plt.subplots(figsize=(4, 4))
    collection = axis.hexbin(
        receiver_frame.easting_m.to_numpy() / 1000,
        receiver_frame.northing_m.to_numpy() / 1000,
        gridsize=65,
        mincnt=1,
    )
    offsets = np.asarray(collection.get_offsets(), dtype=float)
    counts = np.asarray(collection.get_array(), dtype=float)
    base_vertices = np.asarray(collection.get_paths()[0].vertices, dtype=float)
    hex_geometries = [
        Polygon((base_vertices + center) * 1000) for center in offsets
    ]
    plt.close(figure)
    if int(round(float(counts.sum()))) != len(receivers):
        raise RuntimeError("Receiver hexbin counts do not sum to receiver feature count")
    hexbins = gpd.GeoDataFrame(
        {
            "hexbin_id": np.arange(1, len(counts) + 1, dtype=np.int32),
            "receiver_count": counts.astype(np.int32),
            "cartographic_gridsize": 65,
        },
        geometry=hex_geometries,
        crs=CRS_UTM,
    )
    metadata = {
        "treated_sources": int(len(sources)),
        "fixed_receivers": int(len(receivers)),
        "receiver_density_hexagons": int(len(hexbins)),
        "receiver_density_count_sum": int(hexbins.receiver_count.sum()),
        "cohorts": int(len(designs)),
        "unique_controls": int(attrition["unique_controls_used"]),
    }
    return sources, receivers, hexbins, metadata


def component_membership(tiles: pd.DataFrame) -> dict[tuple[int, int], str]:
    selected = tiles.loc[tiles.reference_selected == 1]
    coordinates = {(int(row.tile_x), int(row.tile_y)) for row in selected.itertuples()}
    visited: set[tuple[int, int]] = set()
    membership: dict[tuple[int, int], str] = {}
    components: list[list[tuple[int, int]]] = []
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
    for index, component in enumerate(components, start=1):
        zone_id = f"C{index:02d}"
        for coordinate in component:
            membership[coordinate] = zone_id
    return membership


def as_multipolygon(geometry) -> MultiPolygon:
    if geometry.geom_type == "Polygon":
        return MultiPolygon([geometry])
    if geometry.geom_type == "MultiPolygon":
        return geometry
    polygons = [part for part in geometry.geoms if part.geom_type == "Polygon"]
    return MultiPolygon(polygons)


def build_figure11_layers() -> tuple[list[tuple[str, gpd.GeoDataFrame]], dict]:
    raw_tiles = pd.read_csv(WP8_TILES)
    raw_tiles = raw_tiles.loc[raw_tiles.tile_m == REFERENCE_SCALE_M].copy()
    if len(raw_tiles) != 741:
        raise RuntimeError(f"Expected 741 reference tiles, found {len(raw_tiles)}")
    tiles = raw_tiles.rename(
        columns={
            "score_submitted_reference": "reference_score",
            "rank_submitted_reference": "reference_rank",
            "percentile_submitted_reference": "reference_percentile",
        }
    )
    selected_count = int(math.ceil(REFERENCE_TOP_SHARE * len(tiles)))
    tiles["reference_selected"] = (tiles.reference_rank <= selected_count).astype(np.int8)
    membership = component_membership(tiles)
    tiles["zone_id"] = [
        membership.get((int(row.tile_x), int(row.tile_y)))
        for row in tiles.itertuples()
    ]

    zones = pd.read_csv(WP8_ZONES)
    if set(membership.values()) != set(zones.zone_id):
        raise RuntimeError("Reconstructed connected-zone IDs do not match WP8 zone table")
    zone_attributes = zones.rename(
        columns={
            "rank_by_mean": "zone_rank_mean",
            "rank_by_sum": "zone_rank_sum",
            "mean_score": "zone_mean_score",
            "sum_score": "zone_sum_score",
            "mean_heat": "zone_mean_heat",
            "mean_support_reach": "zone_mean_support_reach",
        }
    )
    tiles = tiles.merge(
        zone_attributes[
            [
                "zone_id",
                "zone_rank_mean",
                "zone_rank_sum",
                "zone_mean_score",
                "zone_sum_score",
            ]
        ],
        on="zone_id",
        how="left",
        validate="m:1",
    )
    tiles["zone_top10_mean"] = (
        tiles.zone_rank_mean.notna() & (tiles.zone_rank_mean <= 10)
    ).astype(np.int8)

    # Keep only fields needed to reproduce and audit Figure 11. In particular, do
    # not export the retired coefficient-scaled fan-out field or the unused score
    # variants into the collaborator-facing package.
    tiles = tiles[
        [
            "tile_id",
            "tile_x",
            "tile_y",
            "tile_m",
            "source_count",
            "lon",
            "lat",
            "easting_m",
            "northing_m",
            "may_sep_lst_mean",
            "support_reach_mean",
            "eligible_receiver_count_mean",
            "heat_z",
            "reach_z",
            "density_z",
            "reference_score",
            "reference_rank",
            "reference_percentile",
            "reference_selected",
            "zone_id",
            "zone_rank_mean",
            "zone_rank_sum",
            "zone_mean_score",
            "zone_sum_score",
            "zone_top10_mean",
        ]
    ]

    tile_geometry = [
        box(
            int(row.tile_x) * REFERENCE_SCALE_M,
            int(row.tile_y) * REFERENCE_SCALE_M,
            (int(row.tile_x) + 1) * REFERENCE_SCALE_M,
            (int(row.tile_y) + 1) * REFERENCE_SCALE_M,
        )
        for row in tiles.itertuples()
    ]
    all_tiles = gpd.GeoDataFrame(tiles, geometry=tile_geometry, crs=CRS_UTM)
    selected_tiles = all_tiles.loc[all_tiles.reference_selected == 1].copy()
    if len(selected_tiles) != 75:
        raise RuntimeError(f"Expected 75 selected reference tiles, found {len(selected_tiles)}")

    display_points = gpd.GeoDataFrame(
        tiles.drop(columns="geometry", errors="ignore"),
        geometry=gpd.points_from_xy(tiles.easting_m, tiles.northing_m),
        crs=CRS_UTM,
    )

    zone_geometries: dict[str, MultiPolygon] = {}
    for zone_id, group in selected_tiles.groupby("zone_id"):
        zone_geometries[str(zone_id)] = as_multipolygon(
            union_all(group.geometry.to_numpy())
        )
    zone_frame = zone_attributes.copy()
    zone_frame["zone_top10_mean"] = (zone_frame.zone_rank_mean <= 10).astype(np.int8)
    zone_frame["map_label"] = np.where(
        zone_frame.zone_top10_mean == 1,
        zone_frame.zone_rank_mean.astype(str),
        "",
    )
    dissolved_zones = gpd.GeoDataFrame(
        zone_frame,
        geometry=[zone_geometries[zone_id] for zone_id in zone_frame.zone_id],
        crs=CRS_UTM,
    )

    transformer = Transformer.from_crs("EPSG:4326", CRS_UTM, always_xy=True)
    label_e, label_n = transformer.transform(zone_frame.lon, zone_frame.lat)
    label_frame = zone_frame.drop(columns="geometry", errors="ignore").copy()
    zone_label_points = gpd.GeoDataFrame(
        label_frame,
        geometry=gpd.points_from_xy(label_e, label_n),
        crs=CRS_UTM,
    )

    # Confirm that reconstructed membership reproduces zone summary counts.
    reconstructed = (
        selected_tiles.groupby("zone_id")
        .agg(tile_count=("tile_id", "size"), source_count=("source_count", "sum"))
        .reset_index()
        .merge(zones[["zone_id", "tile_count", "source_count"]], on="zone_id")
    )
    if not (
        (reconstructed.tile_count_x == reconstructed.tile_count_y).all()
        and (reconstructed.source_count_x == reconstructed.source_count_y).all()
    ):
        raise RuntimeError("Figure 11 reconstructed zone membership failed count checks")

    lower_clip = float(raw_tiles.score_submitted_reference.quantile(0.02))
    upper_clip = float(raw_tiles.score_submitted_reference.quantile(0.98))
    metadata = {
        "all_tiles": int(len(all_tiles)),
        "selected_tiles": int(len(selected_tiles)),
        "connected_zones": int(len(dissolved_zones)),
        "top10_mean_zones": int(dissolved_zones.zone_top10_mean.sum()),
        "selected_historical_sources": int(selected_tiles.source_count.sum()),
        "reference_score_formula": "0.4*heat_z + 0.4*reach_z + 0.2*density_z",
        "reference_score_display_clip_02_98": [lower_clip, upper_clip],
        "zone_adjacency": "8-neighbor (queen)",
        "zone_map_label_field": "zone_rank_mean",
    }
    layers = [
        ("reference_tiles_1km", all_tiles),
        ("reference_tile_display_points", display_points),
        ("reference_top_decile_tiles", selected_tiles),
        ("connected_zones_1km", dissolved_zones),
        ("zone_label_points", zone_label_points),
    ]
    return layers, metadata


def build_figure12_layers() -> tuple[list[tuple[str, gpd.GeoDataFrame]], pd.DataFrame, dict]:
    stability = pd.read_csv(WP8_STABILITY)
    support = pd.read_csv(WP8_SUPPORT)
    keep_support = support[["pixel_id", "easting_m", "northing_m"]]
    frame = stability.merge(keep_support, on="pixel_id", how="left", validate="1:1")
    if len(frame) != 8_939 or frame.easting_m.isna().any():
        raise RuntimeError("Figure 12D source/support merge failed")
    class_order = {
        "stable_high": 1,
        "conditional_high": 2,
        "sensitive": 3,
        "rarely_selected": 4,
        "never_selected": 5,
    }
    class_label = {
        "stable_high": "Stable high (>=75%)",
        "conditional_high": "Conditional high (50% to <75%)",
        "sensitive": "Sensitive (25% to <50%)",
        "rarely_selected": "Rarely selected (>0% to <25%)",
        "never_selected": "Never selected (0%)",
    }
    frame["class_order"] = frame.stability_class.map(class_order).astype(np.int8)
    frame["class_label"] = frame.stability_class.map(class_label)
    points = projected_points(frame)

    summary = (
        frame.groupby(["class_order", "stability_class", "class_label"], as_index=False)
        .agg(pixel_count=("pixel_id", "size"))
        .sort_values("class_order")
    )
    summary["pixel_share"] = summary.pixel_count / len(frame)
    metadata = {
        "historical_support_pixels": int(len(points)),
        "scenario_count": int(frame.scenario_count.iloc[0]),
        "selected_count_sum": int(frame.selected_scenarios.sum()),
        "class_counts": dict(
            zip(summary.stability_class, summary.pixel_count.astype(int))
        ),
        "primary_symbology_field": "selection_frequency",
        "primary_symbology_range": [0.0, 1.0],
        "classification_field": "stability_class",
    }
    return [("scenario_stability_points", points)], summary, metadata


def validate_geopackage(path: Path) -> dict:
    layers = pyogrio.list_layers(path)
    output: dict[str, object] = {
        "path": str(path.relative_to(REPO_DIR)),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "layers": {},
    }
    for layer_name, geometry_type in layers:
        if geometry_type is None:
            connection = sqlite3.connect(path)
            try:
                count = int(
                    connection.execute(
                        f'SELECT COUNT(*) FROM "{layer_name}"'
                    ).fetchone()[0]
                )
            finally:
                connection.close()
            output["layers"][layer_name] = {
                "feature_count": count,
                "geometry_type": None,
                "crs": None,
            }
            continue
        frame = gpd.read_file(path, layer=layer_name, engine="pyogrio")
        output["layers"][layer_name] = {
            "feature_count": int(len(frame)),
            "geometry_type": geometry_type,
            "crs": str(frame.crs),
            "all_geometry_present": bool(frame.geometry.notna().all()),
            "all_geometry_valid": bool(frame.geometry.is_valid.all()),
            "bounds": [float(value) for value in frame.total_bounds],
        }
        if not frame.geometry.notna().all() or not frame.geometry.is_valid.all():
            raise RuntimeError(f"Invalid or missing geometry in {path.name}:{layer_name}")
    return output


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = json.loads(WP7_REPORT.read_text())

    print("Reconstructing Figure 10C map sample...")
    sources, receivers, receiver_hexbins, figure10_metadata = (
        reconstruct_figure10_map_layers(report)
    )
    write_feature_layers(
        FIG10_GPKG,
        [
            ("preferred_sources", sources),
            ("fixed_receivers", receivers),
            ("receiver_density_hexbin", receiver_hexbins),
        ],
    )
    print("Building Figure 11 true tile and connected-zone geometries...")
    figure11_layers, figure11_metadata = build_figure11_layers()
    write_feature_layers(FIG11_GPKG, figure11_layers)

    print("Building Figure 12D stability points...")
    figure12_layers, stability_summary, figure12_metadata = build_figure12_layers()
    write_feature_layers(FIG12_GPKG, figure12_layers)
    add_attribute_table(
        FIG12_GPKG,
        "stability_class_summary",
        stability_summary,
        "Counts and shares for the five specification-stability classes.",
    )

    print("Validating GeoPackages...")
    validation = [
        validate_geopackage(FIG10_GPKG),
        validate_geopackage(FIG11_GPKG),
        validate_geopackage(FIG12_GPKG),
    ]
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "coordinate_reference_system": {
            "name": "WGS 84 / UTM zone 40N",
            "epsg": 32640,
            "linear_units": "metres",
        },
        "scientific_scope": {
            "figure10c": "Estimating-sample geography; not causal cooling intensity.",
            "figure11": (
                "Retrospective thermal-support geography; not causal cooling, total benefit, "
                "or a ranking of ungreened planting sites."
            ),
            "figure12d": (
                "Specification stability across 54 planning assumptions; not a causal-effect "
                "confidence interval."
            ),
        },
        "inputs": {
            str(path.relative_to(REPO_DIR)): sha256_file(path)
            for path in (WP7_REPORT, WP8_SUPPORT, WP8_TILES, WP8_ZONES, WP8_STABILITY)
        },
        "figure10": figure10_metadata,
        "figure11": figure11_metadata,
        "figure12d": figure12_metadata,
        "validation": validation,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    print("Wrote:")
    for path in (FIG10_GPKG, FIG11_GPKG, FIG12_GPKG, MANIFEST):
        print(f"  {path.relative_to(REPO_DIR)} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
