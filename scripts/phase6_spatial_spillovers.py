#!/usr/bin/env python3
"""
Phase 6 - Spatial spillovers for NDVI -> LST cooling.

Implements two complementary two-way FE specifications on the ever-green risk set:

1) Ring models (estimated separately for r in {1, 2, 3}):
       LST_it = beta * NDVI_it + theta_r * (RingNDVI_it^(r) - NDVI_it) + alpha_i + gamma_t + eps_it

   where RingNDVI^(r) is the mean NDVI among neighbors in the Chebyshev ring
   exactly r pixels away. The spillover term is expressed as neighboring NDVI
   in excess of the focal pixel's own NDVI to reduce direct/spatial collinearity.

2) Distance-decay lag model:
       LST_it = beta * NDVI_it + phi_0 * (S_it - NDVI_it)
                                 + phi_1 * (S_i,t-1 - NDVI_i,t-1)
                                 + phi_2 * (S_i,t-2 - NDVI_i,t-2)
                                 + alpha_i + gamma_t + eps_it

   where S_it is an inverse-distance weighted mean NDVI among neighbors within
   a 3-pixel radius, excluding the focal pixel.

Inference:
  - pixel-clustered SEs
  - spatial block-clustered SEs using 1 km and 2 km tiles

Implementation notes:
  - The outcome / own-NDVI series are loaded from the cached Phase 5e ever-green
    risk-set matrices.
  - Neighbor exposures are built from an expanded pixel set: all pixels that lie
    within 3 pixels of at least one risk-set pixel. This keeps nearby non-risk
    pixels in the spillover exposure without having to materialize the full grid.
  - Exposures are cached to disk for reuse.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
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
import scipy.sparse as sp
from pyproj import Transformer
from scipy import stats


REPO_DIR = Path(__file__).parent.parent
DATA_DIR = REPO_DIR / "data" / "analysis"
PANEL_FILE = DATA_DIR / "panel_enriched.parquet"
COORDS_FILE = DATA_DIR / "coordinates.parquet"

REPORT_DIR = REPO_DIR / "reports"
FIGS_DIR = REPORT_DIR / "Figs"
CACHE_DIR_DEFAULT = REPORT_DIR / "cache" / "phase6"
PHASE5E_CACHE_DIR = REPORT_DIR / "cache" / "phase5e"

# Panel start/end (Apr 2013 .. Dec 2024)
START_YEAR = 2013
START_MONTH = 4
END_YEAR = 2024
END_MONTH = 12

START_TIME_IDX = START_YEAR * 12 + START_MONTH
END_TIME_IDX = END_YEAR * 12 + END_MONTH
T_MONTHS = END_TIME_IDX - START_TIME_IDX + 1  # 141
PHASE5E_K_PRE = 12
PHASE5E_K_POST = 24


@dataclass(frozen=True)
class Params:
    ndvi_threshold: float
    min_green_months: int
    max_radius: int
    lag_months: int
    tile_meters: tuple[int, ...]
    threads: int
    batch_rows: int
    max_iter_demean: int
    tag: str
    cache_dir: str
    use_cache: bool


@dataclass(frozen=True)
class ModelResult:
    coefficients: dict[str, float]
    se_pixel: dict[str, float]
    se_tile: dict[str, dict[str, float]]
    t_tile: dict[str, dict[str, float]]
    p_tile: dict[str, dict[str, float]]
    ci95_tile: dict[str, dict[str, list[float]]]
    within_r2: float
    observations: int
    pixels_with_any_obs: int
    clusters_tile: dict[str, int]


def load_treatment_times(tag: str) -> pd.DataFrame:
    p = REPORT_DIR / f"phase5e_treatment_times_extensive_{tag}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"Phase 5e treatment times parquet not found: {p}")
    return pd.read_parquet(p)[["pixel_id", "t0_time_idx"]]


def parse_args() -> Params:
    p = argparse.ArgumentParser(description="Phase 6: spatial spillovers on the ever-green risk set")
    p.add_argument("--ndvi-threshold", type=float, default=0.2)
    p.add_argument("--min-green-months", type=int, default=3)
    p.add_argument("--max-radius", type=int, default=3)
    p.add_argument("--lag-months", type=int, default=2, help="Max spillover lag for the distance-decay model")
    p.add_argument(
        "--tile-meters",
        type=str,
        default="1000,2000",
        help="Comma-separated spatial block sizes in meters for clustered inference",
    )
    p.add_argument("--threads", type=int, default=8)
    p.add_argument(
        "--batch-rows",
        type=int,
        default=2_000_000,
        help="Arrow batch size for streaming filtered NDVI rows into the Phase 6 cache",
    )
    p.add_argument("--max-iter-demean", type=int, default=10)
    p.add_argument("--tag", type=str, default="final")
    p.add_argument("--cache-dir", type=str, default=str(CACHE_DIR_DEFAULT))
    p.add_argument("--no-cache", action="store_true", help="Rebuild all cached Phase 6 arrays")
    a = p.parse_args()

    tile_vals = tuple(sorted({int(x.strip()) for x in str(a.tile_meters).split(",") if x.strip()}))
    if not tile_vals:
        raise SystemExit("--tile-meters must contain at least one positive integer")
    if any(v <= 0 for v in tile_vals):
        raise SystemExit("--tile-meters values must be > 0")
    if int(a.max_radius) != 3:
        raise SystemExit("This Phase 6 implementation currently supports --max-radius 3 only")
    if int(a.lag_months) != 2:
        raise SystemExit("This Phase 6 implementation currently supports --lag-months 2 only")
    if int(a.batch_rows) < 100_000:
        raise SystemExit("--batch-rows should be >= 100000")
    if int(a.max_iter_demean) < 1:
        raise SystemExit("--max-iter-demean must be >= 1")

    return Params(
        ndvi_threshold=float(a.ndvi_threshold),
        min_green_months=int(a.min_green_months),
        max_radius=int(a.max_radius),
        lag_months=int(a.lag_months),
        tile_meters=tile_vals,
        threads=int(a.threads),
        batch_rows=int(a.batch_rows),
        max_iter_demean=int(a.max_iter_demean),
        tag=str(a.tag).strip(),
        cache_dir=str(a.cache_dir),
        use_cache=not bool(a.no_cache),
    )


def find_riskset_cache_meta(cache_dir: Path, ndvi_threshold: float, min_green_months: int) -> dict:
    metas = sorted(cache_dir.glob("riskset_*.json"))
    for mp in metas:
        meta = json.loads(mp.read_text())
        rs = meta.get("risk_set", {})
        if (
            float(rs.get("ndvi_threshold")) == float(ndvi_threshold)
            and int(rs.get("min_green_months")) == int(min_green_months)
            and rs.get("test_pixels", None) is None
        ):
            return meta
    raise FileNotFoundError(
        f"No matching Phase 5e risk-set cache found in {cache_dir} for ndvi_threshold={ndvi_threshold}, "
        f"min_green_months={min_green_months}."
    )


def load_riskset_matrices(meta: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pixel_ids = np.load(meta["artifacts"]["pixel_ids_path"], mmap_mode="r").astype(np.int64, copy=False)
    ndvi = np.load(meta["artifacts"]["ndvi_path"], mmap_mode="r")
    lst = np.load(meta["artifacts"]["lst_path"], mmap_mode="r")
    if ndvi.shape != (pixel_ids.size, T_MONTHS) or lst.shape != (pixel_ids.size, T_MONTHS):
        raise RuntimeError("Cached Phase 5e matrices have unexpected shapes; rebuild the Phase 5e cache.")
    return pixel_ids, ndvi, lst


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def npy_cache_path(cache_dir: Path, stem: str, tag: str) -> Path:
    return cache_dir / f"{stem}_{tag}.npy"


def json_cache_path(cache_dir: Path, stem: str, tag: str) -> Path:
    return cache_dir / f"{stem}_{tag}.json"


def load_full_coordinates() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    con = duckdb.connect()
    df = con.execute(
        f"SELECT pixel_id, lon, lat FROM read_parquet('{COORDS_FILE}') ORDER BY pixel_id"
    ).fetchdf()
    pixel_id = df["pixel_id"].to_numpy(dtype=np.int64, copy=False)
    lon = df["lon"].to_numpy(dtype=np.float64, copy=False)
    lat = df["lat"].to_numpy(dtype=np.float64, copy=False)
    return pixel_id, lon, lat


def build_grid_index(
    pixel_id: np.ndarray, lon: np.ndarray, lat: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lon_vals = np.sort(np.unique(lon))
    lat_vals = np.sort(np.unique(lat))
    cols = np.searchsorted(lon_vals, lon).astype(np.int32, copy=False)
    rows = np.searchsorted(lat_vals, lat).astype(np.int32, copy=False)

    n_rows = int(lat_vals.size)
    n_cols = int(lon_vals.size)
    grid = np.full((n_rows, n_cols), -1, dtype=np.int32)
    grid[rows, cols] = pixel_id.astype(np.int32, copy=False)

    max_pid = int(pixel_id.max())
    row_by_pid = np.full(max_pid + 1, -1, dtype=np.int32)
    col_by_pid = np.full(max_pid + 1, -1, dtype=np.int32)
    row_by_pid[pixel_id] = rows
    col_by_pid[pixel_id] = cols
    return lon_vals, lat_vals, grid, row_by_pid, col_by_pid


def build_expanded_pixel_set(
    grid: np.ndarray,
    row_by_pid: np.ndarray,
    col_by_pid: np.ndarray,
    risk_pixels: np.ndarray,
    max_radius: int,
) -> np.ndarray:
    max_pid = int(row_by_pid.size - 1)
    expanded = np.zeros(max_pid + 1, dtype=bool)
    expanded[risk_pixels] = True

    risk_rows = row_by_pid[risk_pixels]
    risk_cols = col_by_pid[risk_pixels]
    n_rows, n_cols = grid.shape

    for dr in range(-max_radius, max_radius + 1):
        for dc in range(-max_radius, max_radius + 1):
            if dr == 0 and dc == 0:
                continue
            if max(abs(dr), abs(dc)) > max_radius:
                continue
            valid = (
                (risk_rows + dr >= 0)
                & (risk_rows + dr < n_rows)
                & (risk_cols + dc >= 0)
                & (risk_cols + dc < n_cols)
            )
            if not np.any(valid):
                continue
            nbr = grid[risk_rows[valid] + dr, risk_cols[valid] + dc]
            nbr = nbr[nbr >= 0]
            if nbr.size:
                expanded[nbr] = True

    return np.flatnonzero(expanded).astype(np.int64, copy=False)


def build_neighbor_weights(
    grid: np.ndarray,
    row_by_pid: np.ndarray,
    col_by_pid: np.ndarray,
    risk_pixels: np.ndarray,
    expanded_pixels: np.ndarray,
    max_radius: int,
    dx_m: float,
    dy_m: float,
) -> dict[str, sp.csr_matrix]:
    exp_idx_by_pid = np.full(int(row_by_pid.size), -1, dtype=np.int32)
    exp_idx_by_pid[expanded_pixels] = np.arange(expanded_pixels.size, dtype=np.int32)

    risk_rows = row_by_pid[risk_pixels]
    risk_cols = col_by_pid[risk_pixels]
    n_risk = int(risk_pixels.size)
    n_exp = int(expanded_pixels.size)
    n_rows, n_cols = grid.shape

    ring_rows: dict[int, list[np.ndarray]] = {1: [], 2: [], 3: []}
    ring_cols: dict[int, list[np.ndarray]] = {1: [], 2: [], 3: []}
    ring_data: dict[int, list[np.ndarray]] = {1: [], 2: [], 3: []}
    decay_rows: list[np.ndarray] = []
    decay_cols: list[np.ndarray] = []
    decay_data: list[np.ndarray] = []

    for dr in range(-max_radius, max_radius + 1):
        for dc in range(-max_radius, max_radius + 1):
            if dr == 0 and dc == 0:
                continue
            cheb = max(abs(dr), abs(dc))
            if cheb > max_radius:
                continue

            valid = (
                (risk_rows + dr >= 0)
                & (risk_rows + dr < n_rows)
                & (risk_cols + dc >= 0)
                & (risk_cols + dc < n_cols)
            )
            if not np.any(valid):
                continue

            base_idx = np.flatnonzero(valid).astype(np.int32, copy=False)
            nbr_pid = grid[risk_rows[valid] + dr, risk_cols[valid] + dc]
            present = nbr_pid >= 0
            if not np.any(present):
                continue

            rows = base_idx[present]
            nbr_pid = nbr_pid[present].astype(np.int64, copy=False)
            cols = exp_idx_by_pid[nbr_pid]

            ring_rows[cheb].append(rows)
            ring_cols[cheb].append(cols)
            ring_data[cheb].append(np.ones(rows.size, dtype=np.float32))

            dist = math.sqrt((dx_m * dc) ** 2 + (dy_m * dr) ** 2)
            decay_rows.append(rows)
            decay_cols.append(cols)
            decay_data.append(np.full(rows.size, 1.0 / dist, dtype=np.float32))

    mats: dict[str, sp.csr_matrix] = {}
    for ring in (1, 2, 3):
        data = np.concatenate(ring_data[ring]) if ring_data[ring] else np.empty(0, dtype=np.float32)
        rows = np.concatenate(ring_rows[ring]) if ring_rows[ring] else np.empty(0, dtype=np.int32)
        cols = np.concatenate(ring_cols[ring]) if ring_cols[ring] else np.empty(0, dtype=np.int32)
        mats[f"ring{ring}"] = sp.csr_matrix((data, (rows, cols)), shape=(n_risk, n_exp), dtype=np.float32)

    mats["decay"] = sp.csr_matrix(
        (
            np.concatenate(decay_data) if decay_data else np.empty(0, dtype=np.float32),
            (
                np.concatenate(decay_rows) if decay_rows else np.empty(0, dtype=np.int32),
                np.concatenate(decay_cols) if decay_cols else np.empty(0, dtype=np.int32),
            ),
        ),
        shape=(n_risk, n_exp),
        dtype=np.float32,
    )
    return mats


def build_expanded_ndvi_cache(
    cache_path: Path,
    meta_path: Path,
    expanded_pixels: np.ndarray,
    params: Params,
) -> np.ndarray:
    if params.use_cache and cache_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if int(meta.get("n_pixels", -1)) == int(expanded_pixels.size) and int(meta.get("t_months", -1)) == T_MONTHS:
            print(f"  Reusing expanded NDVI cache: {cache_path.name}")
            return np.load(cache_path, mmap_mode="r")

    print("\n[Phase 6] Building expanded-neighborhood NDVI cache...")
    t0 = time.time()
    arr = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.float32, shape=(expanded_pixels.size, T_MONTHS))
    arr[:] = np.nan

    exp_lookup = np.full(int(expanded_pixels.max()) + 1, -1, dtype=np.int32)
    exp_lookup[expanded_pixels] = np.arange(expanded_pixels.size, dtype=np.int32)

    con = duckdb.connect()
    con.execute(f"PRAGMA threads={params.threads}")
    expanded_df = pd.DataFrame({"pixel_id": expanded_pixels})
    con.register("expanded_ids_tbl", expanded_df)

    con.execute(
        f"""
        SELECT
            p.pixel_id,
            CAST((p.year * 12 + p.month) - {START_TIME_IDX} AS INTEGER) AS time_idx,
            CAST(p.ndvi AS FLOAT) AS ndvi
        FROM read_parquet('{PANEL_FILE}') p
        INNER JOIN expanded_ids_tbl e USING (pixel_id)
        WHERE p.ndvi IS NOT NULL
        """
    )

    reader = con.fetch_record_batch(rows_per_batch=params.batch_rows)
    rows_seen = 0
    for batch_no, batch in enumerate(reader, start=1):
        df = batch.to_pandas()
        if df.empty:
            continue
        idx = exp_lookup[df["pixel_id"].to_numpy(dtype=np.int64, copy=False)]
        tt = df["time_idx"].to_numpy(dtype=np.int16, copy=False)
        vv = df["ndvi"].to_numpy(dtype=np.float32, copy=False)
        arr[idx, tt] = vv
        rows_seen += int(df.shape[0])
        if batch_no % 10 == 0:
            print(f"    ... streamed {rows_seen:,} non-null NDVI rows")

    arr.flush()
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cache_path": str(cache_path),
        "n_pixels": int(expanded_pixels.size),
        "t_months": int(T_MONTHS),
        "rows_streamed_non_null": int(rows_seen),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"  Expanded NDVI cache ready in {time.time() - t0:.1f}s")
    return np.load(cache_path, mmap_mode="r")


def compute_exposure_cache(
    exposure_name: str,
    cache_path: Path,
    meta_path: Path,
    W: sp.csr_matrix,
    expanded_ndvi: np.ndarray,
    params: Params,
) -> np.ndarray:
    fingerprint = hashlib.sha256()
    fingerprint.update(memoryview(W.indptr).cast("B"))
    fingerprint.update(memoryview(W.indices).cast("B"))
    fingerprint.update(memoryview(W.data).cast("B"))
    matrix_fingerprint = fingerprint.hexdigest()
    if params.use_cache and cache_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if (
            int(meta.get("n_pixels", -1)) == int(W.shape[0])
            and int(meta.get("t_months", -1)) == T_MONTHS
            and meta.get("exposure_name") == exposure_name
            and int(meta.get("matrix_nonzeros", -1)) == int(W.nnz)
            and meta.get("matrix_sha256") == matrix_fingerprint
        ):
            print(f"  Reusing {exposure_name} exposure cache: {cache_path.name}")
            return np.load(cache_path, mmap_mode="r")

    print(f"\n[Phase 6] Computing {exposure_name} exposure cache...")
    t0 = time.time()
    out = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.float32, shape=(W.shape[0], T_MONTHS))
    out[:] = np.nan

    for t in range(T_MONTHS):
        ndvi_t = expanded_ndvi[:, t]
        filled = np.where(np.isnan(ndvi_t), 0.0, ndvi_t).astype(np.float32, copy=False)
        valid = (~np.isnan(ndvi_t)).astype(np.float32, copy=False)
        numer = W @ filled
        denom = W @ valid
        exposure_t = np.full(numer.shape, np.nan, dtype=np.float32)
        np.divide(numer, denom, out=exposure_t, where=denom > 0)
        out[:, t] = exposure_t
        if (t + 1) % 24 == 0 or t == T_MONTHS - 1:
            print(f"    ... months completed: {t + 1}/{T_MONTHS}")

    out.flush()

    available = np.asarray(W @ np.ones(W.shape[1], dtype=np.float32))
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "exposure_name": exposure_name,
        "cache_path": str(cache_path),
        "n_pixels": int(W.shape[0]),
        "t_months": int(T_MONTHS),
        "matrix_nonzeros": int(W.nnz),
        "matrix_sha256": matrix_fingerprint,
        "mean_static_neighbor_weight": float(np.mean(available)),
        "median_static_neighbor_weight": float(np.median(available)),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"  {exposure_name} cache ready in {time.time() - t0:.1f}s")
    return np.load(cache_path, mmap_mode="r")


def summarize_array(arr: np.ndarray) -> dict[str, float]:
    x = np.asarray(arr, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    return {
        "n": int(x.size),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "p90": float(np.quantile(x, 0.90)),
        "p95": float(np.quantile(x, 0.95)),
        "p99": float(np.quantile(x, 0.99)),
        "max": float(np.max(x)),
    }


def compute_fanout_from_weights(W: sp.csr_matrix, coef: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    denom = np.asarray(W @ np.ones(W.shape[1], dtype=np.float32)).reshape(-1).astype(np.float64, copy=False)
    inv_denom = np.where(denom > 0, 1.0 / denom, 0.0)
    multiplier = np.asarray(W.T @ inv_denom).reshape(-1).astype(np.float32, copy=False)

    W_presence = W.copy()
    W_presence.data = np.ones_like(W_presence.data, dtype=np.float32)
    receiver_count = np.asarray(W_presence.T @ np.ones(W.shape[0], dtype=np.float32)).reshape(-1).astype(np.int32, copy=False)

    cooling_per_0p1 = (-float(coef) * 0.1 * multiplier).astype(np.float32, copy=False)
    return multiplier, receiver_count, cooling_per_0p1


def plot_fanout(
    lon: np.ndarray,
    lat: np.ndarray,
    risk_mask: np.ndarray,
    treated_mask: np.ndarray,
    cooling_per_0p1: np.ndarray,
    out_path: Path,
) -> None:
    risk_vals = cooling_per_0p1[risk_mask]
    treated_vals = cooling_per_0p1[treated_mask]
    vmax = float(np.quantile(risk_vals[np.isfinite(risk_vals)], 0.99))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))

    ax = axes[0]
    ax.hist(risk_vals, bins=60, alpha=0.75, color="#2E7D32", label="Ever-green risk set")
    if treated_vals.size > 0:
        ax.hist(treated_vals, bins=60, alpha=0.55, color="#C62828", label="Phase 5e treated (supported)")
    ax.set_xlabel("Outgoing cooling footprint per +0.1 NDVI (sum of nearby receiver °C)")
    ax.set_ylabel("Pixels")
    ax.set_title("Fan-Out Distribution")
    ax.legend(frameon=False)

    ax = axes[1]
    sc = ax.scatter(
        lon[risk_mask],
        lat[risk_mask],
        c=np.clip(risk_vals, 0.0, vmax),
        s=1.2,
        cmap="YlGnBu",
        linewidths=0,
        rasterized=True,
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Fan-Out Footprint Map (Risk Set)")
    ax.set_aspect("equal", adjustable="box")
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cooling footprint per +0.1 NDVI")

    fig.suptitle("Phase 6 Fan-Out Footprint from Contemporaneous Distance-Decay Spillover")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def shift_right(arr: np.ndarray, lag: int) -> np.ndarray:
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    if lag == 0:
        out[:] = np.asarray(arr, dtype=np.float32)
    else:
        out[:, lag:] = np.asarray(arr[:, :-lag], dtype=np.float32)
    return out


def build_tile_codes(lon: np.ndarray, lat: np.ndarray, tile_meters: int) -> np.ndarray:
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32640", always_xy=True)
    east, north = transformer.transform(lon, lat)
    tile_x = np.floor_divide(np.asarray(east, dtype=np.int64), int(tile_meters))
    tile_y = np.floor_divide(np.asarray(north, dtype=np.int64), int(tile_meters))
    _, code = np.unique(np.stack([tile_x, tile_y], axis=1), axis=0, return_inverse=True)
    return code.astype(np.int32, copy=False)


def build_common_mask(y: np.ndarray, x_list: list[np.ndarray]) -> np.ndarray:
    mask = np.isfinite(y)
    for x in x_list:
        mask &= np.isfinite(x)
    return mask


def demean_to_cache(
    arr: np.ndarray,
    mask: np.ndarray,
    out_path: Path,
    max_iter: int,
) -> Path:
    z = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=arr.shape)
    z[:] = np.where(mask, arr, 0.0).astype(np.float32, copy=False)

    row_counts = mask.sum(axis=1).astype(np.float64, copy=False)
    col_counts = mask.sum(axis=0).astype(np.float64, copy=False)
    row_counts_safe = np.where(row_counts > 0, row_counts, 1.0)
    col_counts_safe = np.where(col_counts > 0, col_counts, 1.0)

    for _ in range(max_iter):
        row_mean = (z.sum(axis=1, dtype=np.float64) / row_counts_safe).astype(np.float32, copy=False)
        z -= row_mean[:, None]
        z *= mask

        col_mean = (z.sum(axis=0, dtype=np.float64) / col_counts_safe).astype(np.float32, copy=False)
        z -= col_mean[None, :]
        z *= mask

    z.flush()
    return out_path


def crossprod_sum(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(a * b, dtype=np.float64))


def cluster_vcov(
    x_paths: list[Path],
    u_path: Path,
    xtx: np.ndarray,
    n_obs: int,
    cluster_codes: np.ndarray,
    active_rows: np.ndarray,
) -> np.ndarray:
    u = np.load(u_path, mmap_mode="r")
    active_codes = cluster_codes[active_rows]
    _, active_codes = np.unique(active_codes, return_inverse=True)
    active_codes = active_codes.astype(np.int32, copy=False)
    g = int(active_codes.max() + 1)
    k = len(x_paths)
    scores = np.zeros((g, k), dtype=np.float64)

    for j, xp in enumerate(x_paths):
        xj = np.load(xp, mmap_mode="r")
        pixel_scores = np.sum(xj * u, axis=1, dtype=np.float64)[active_rows]
        scores[:, j] = np.bincount(active_codes, weights=pixel_scores, minlength=g)

    bread_inv = np.linalg.inv(xtx)
    meat = scores.T @ scores
    vcov = bread_inv @ meat @ bread_inv

    if g > 1 and n_obs > k:
        dfc = (g / (g - 1.0)) * ((n_obs - 1.0) / (n_obs - k))
        vcov *= dfc
    return vcov


def run_fe_model(
    model_name: str,
    y: np.ndarray,
    x_map: dict[str, np.ndarray],
    cluster_codes: dict[str, np.ndarray],
    cache_dir: Path,
    max_iter_demean: int,
) -> ModelResult:
    print(f"\n[Phase 6] Estimating {model_name} ...")
    var_names = list(x_map.keys())
    x_list = [x_map[n] for n in var_names]
    mask = build_common_mask(y, x_list)
    n_obs = int(mask.sum())
    active_rows = mask.any(axis=1)
    pixels_with_obs = int(np.sum(active_rows))
    print(f"  Common-mask observations: {n_obs:,}")
    print(f"  Pixels with any observation: {pixels_with_obs:,}")

    y_path = demean_to_cache(y, mask, cache_dir / f"{model_name}_y_tilde.npy", max_iter_demean)
    x_paths = [
        demean_to_cache(x_map[name], mask, cache_dir / f"{model_name}_{name}_tilde.npy", max_iter_demean)
        for name in var_names
    ]

    y_tilde = np.load(y_path, mmap_mode="r")

    k = len(var_names)
    xtx = np.zeros((k, k), dtype=np.float64)
    xty = np.zeros(k, dtype=np.float64)

    for j, xp in enumerate(x_paths):
        xj = np.load(xp, mmap_mode="r")
        xty[j] = crossprod_sum(xj, y_tilde)
        for l in range(j, k):
            xl = np.load(x_paths[l], mmap_mode="r")
            xtx[j, l] = crossprod_sum(xj, xl)
            xtx[l, j] = xtx[j, l]

    beta = np.linalg.solve(xtx, xty)

    u_path = cache_dir / f"{model_name}_u.npy"
    u = np.lib.format.open_memmap(u_path, mode="w+", dtype=np.float32, shape=y.shape)
    u[:] = y_tilde
    for b, xp in zip(beta, x_paths):
        xj = np.load(xp, mmap_mode="r")
        u -= np.float32(b) * xj
    u *= mask
    u.flush()

    sse = float(np.sum(u * u, dtype=np.float64))
    sst = float(np.sum(y_tilde * y_tilde, dtype=np.float64))
    within_r2 = float(1.0 - sse / sst) if sst > 0 else float("nan")

    vcov_pixel = cluster_vcov(x_paths, u_path, xtx, n_obs, cluster_codes["pixel"], active_rows)
    se_pixel = np.sqrt(np.diag(vcov_pixel))

    se_tile: dict[str, dict[str, float]] = {}
    t_tile: dict[str, dict[str, float]] = {}
    p_tile: dict[str, dict[str, float]] = {}
    ci95_tile: dict[str, dict[str, list[float]]] = {}
    clusters_tile: dict[str, int] = {}

    for key, codes in cluster_codes.items():
        if key == "pixel":
            continue
        vcov = cluster_vcov(x_paths, u_path, xtx, n_obs, codes, active_rows)
        se = np.sqrt(np.diag(vcov))
        g = int(np.unique(codes[active_rows]).size)
        clusters_tile[key] = g
        se_tile[key] = {name: float(se[i]) for i, name in enumerate(var_names)}
        t_tile[key] = {name: float(beta[i] / se[i]) for i, name in enumerate(var_names)}
        p_tile[key] = {
            name: float(2 * (1 - stats.t.cdf(abs(beta[i] / se[i]), df=max(g - 1, 1))))
            for i, name in enumerate(var_names)
        }
        ci95_tile[key] = {
            name: [float(beta[i] - 1.96 * se[i]), float(beta[i] + 1.96 * se[i])]
            for i, name in enumerate(var_names)
        }

    return ModelResult(
        coefficients={name: float(beta[i]) for i, name in enumerate(var_names)},
        se_pixel={name: float(se_pixel[i]) for i, name in enumerate(var_names)},
        se_tile=se_tile,
        t_tile=t_tile,
        p_tile=p_tile,
        ci95_tile=ci95_tile,
        within_r2=within_r2,
        observations=n_obs,
        pixels_with_any_obs=pixels_with_obs,
        clusters_tile=clusters_tile,
    )


def plot_results(
    ring_models: dict[str, ModelResult],
    lag_model: ModelResult,
    tile_key: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))

    ring_labels = ["Ring 1", "Ring 2", "Ring 3"]
    ring_beta = np.array(
        [
            ring_models["ring1"].coefficients["ring1_excess"],
            ring_models["ring2"].coefficients["ring2_excess"],
            ring_models["ring3"].coefficients["ring3_excess"],
        ],
        dtype=float,
    )
    ring_se = np.array(
        [
            ring_models["ring1"].se_tile[tile_key]["ring1_excess"],
            ring_models["ring2"].se_tile[tile_key]["ring2_excess"],
            ring_models["ring3"].se_tile[tile_key]["ring3_excess"],
        ],
        dtype=float,
    )

    ax = axes[0]
    ax.errorbar(
        ring_beta,
        np.arange(len(ring_labels)),
        xerr=1.96 * ring_se,
        fmt="o",
        color="#1B5E20",
        ecolor="#1B5E20",
        capsize=4,
        linewidth=2,
    )
    ax.axvline(0, color="gray", linestyle="--", alpha=0.6)
    ax.set_yticks(np.arange(len(ring_labels)))
    ax.set_yticklabels(ring_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Spillover coefficient (°C per +1.0 excess NDVI)")
    ax.set_title("Ring Spillovers (Separate Models)")

    lag_vars = ["spill_excess_lag0", "spill_excess_lag1", "spill_excess_lag2"]
    lag_labels = ["Excess spill t", "Excess spill t-1", "Excess spill t-2"]
    lag_beta = np.array([lag_model.coefficients[v] for v in lag_vars], dtype=float)
    lag_se = np.array([lag_model.se_tile[tile_key][v] for v in lag_vars], dtype=float)

    ax = axes[1]
    ax.errorbar(
        lag_beta,
        np.arange(len(lag_labels)),
        xerr=1.96 * lag_se,
        fmt="o",
        color="#1565C0",
        ecolor="#1565C0",
        capsize=4,
        linewidth=2,
    )
    ax.axvline(0, color="gray", linestyle="--", alpha=0.6)
    ax.set_yticks(np.arange(len(lag_labels)))
    ax.set_yticklabels(lag_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Spillover coefficient (°C per +1.0 excess NDVI)")
    ax.set_title("Distance-Decay Spillovers")

    fig.suptitle(f"Phase 6 Spatial Spillovers (95% CI, spatial clusters = {tile_key})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    params = parse_args()
    ensure_dir(Path(params.cache_dir))
    ensure_dir(REPORT_DIR)
    ensure_dir(FIGS_DIR)

    print("[Phase 6] Spatial spillovers")
    print(f"  Risk set: ndvi_threshold={params.ndvi_threshold}, min_green_months={params.min_green_months}")
    print(f"  Radius: {params.max_radius} pixels")
    print(f"  Tile sizes: {params.tile_meters}")

    risk_meta = find_riskset_cache_meta(PHASE5E_CACHE_DIR, params.ndvi_threshold, params.min_green_months)
    risk_pixels, risk_ndvi, risk_lst = load_riskset_matrices(risk_meta)
    print(f"  Risk-set pixels: {risk_pixels.size:,}")

    coords_pid, lon_all, lat_all = load_full_coordinates()
    lon_vals, lat_vals, grid, row_by_pid, col_by_pid = build_grid_index(coords_pid, lon_all, lat_all)
    dx_m = 111_320.0 * math.cos(math.radians(float((lat_vals.min() + lat_vals.max()) / 2.0))) * float(np.median(np.diff(lon_vals)))
    dy_m = 111_320.0 * float(np.median(np.diff(lat_vals)))
    print(f"  Grid: {grid.shape[0]:,} rows x {grid.shape[1]:,} cols")
    print(f"  Spacing: {dx_m:.1f}m x {dy_m:.1f}m")

    expanded_pixels = build_expanded_pixel_set(grid, row_by_pid, col_by_pid, risk_pixels, params.max_radius)
    print(f"  Expanded neighbor set (risk + <= {params.max_radius}-pixel neighbors): {expanded_pixels.size:,}")

    mats = build_neighbor_weights(grid, row_by_pid, col_by_pid, risk_pixels, expanded_pixels, params.max_radius, dx_m, dy_m)
    for name, mat in mats.items():
        print(f"  Weight matrix {name}: nnz={mat.nnz:,}")

    cache_dir = Path(params.cache_dir)
    expanded_ndvi_path = npy_cache_path(cache_dir, "expanded_ndvi", params.tag)
    expanded_ndvi_meta_path = json_cache_path(cache_dir, "expanded_ndvi", params.tag)
    expanded_ndvi = build_expanded_ndvi_cache(expanded_ndvi_path, expanded_ndvi_meta_path, expanded_pixels, params)

    exposure_arrays: dict[str, np.ndarray] = {}
    exposure_meta: dict[str, dict] = {}
    for name, W in mats.items():
        ep = npy_cache_path(cache_dir, f"exposure_{name}", params.tag)
        mp = json_cache_path(cache_dir, f"exposure_{name}", params.tag)
        exposure_arrays[name] = compute_exposure_cache(name, ep, mp, W, expanded_ndvi, params)
        exposure_meta[name] = json.loads(mp.read_text())

    risk_lons = lon_all[risk_pixels]
    risk_lats = lat_all[risk_pixels]
    cluster_codes: dict[str, np.ndarray] = {"pixel": np.arange(risk_pixels.size, dtype=np.int32)}
    for tile_m in params.tile_meters:
        cluster_codes[f"tile_{tile_m}m"] = build_tile_codes(risk_lons, risk_lats, tile_m)
        print(f"  Clusters @ {tile_m}m: {int(cluster_codes[f'tile_{tile_m}m'].max() + 1):,}")

    ring_models: dict[str, ModelResult] = {}
    for ring in (1, 2, 3):
        ring_models[f"ring{ring}"] = run_fe_model(
            model_name=f"ring{ring}_model",
            y=risk_lst,
            x_map={
                "own_ndvi": risk_ndvi,
                f"ring{ring}_excess": exposure_arrays[f"ring{ring}"] - risk_ndvi,
            },
            cluster_codes=cluster_codes,
            cache_dir=cache_dir,
            max_iter_demean=params.max_iter_demean,
        )

    decay = exposure_arrays["decay"]
    lag_model = run_fe_model(
        model_name="lag_model",
        y=risk_lst,
        x_map={
            "own_ndvi": risk_ndvi,
            "spill_excess_lag0": decay - risk_ndvi,
            "spill_excess_lag1": shift_right(decay - risk_ndvi, 1),
            "spill_excess_lag2": shift_right(decay - risk_ndvi, 2),
        },
        cluster_codes=cluster_codes,
        cache_dir=cache_dir,
        max_iter_demean=params.max_iter_demean,
    )

    tile_key_for_plot = f"tile_{params.tile_meters[0]}m"
    fig_path = FIGS_DIR / f"phase6_spatial_spillovers_{params.tag}.png"
    plot_results(ring_models, lag_model, tile_key_for_plot, fig_path)

    print("\n[Phase 6] Deriving fan-out footprint ...")
    risk_lookup = np.zeros(coords_pid.size, dtype=bool)
    risk_lookup[risk_pixels] = True
    expanded_in_risk = risk_lookup[expanded_pixels]

    tt = load_treatment_times(params.tag)
    tt = tt.set_index("pixel_id").reindex(risk_pixels).reset_index()
    treated_lookup = np.zeros(coords_pid.size, dtype=bool)
    treated_supported_lookup = np.zeros(coords_pid.size, dtype=bool)
    t0_abs = tt["t0_time_idx"].to_numpy(dtype=np.int32, copy=False)
    t0_rel = t0_abs - START_TIME_IDX
    treated_lookup[risk_pixels] = t0_abs >= 0
    treated_supported_lookup[risk_pixels] = (
        (t0_abs >= 0)
        & (t0_rel >= PHASE5E_K_PRE)
        & (t0_rel <= (T_MONTHS - 1 - PHASE5E_K_POST))
    )
    expanded_treated = treated_lookup[expanded_pixels]
    expanded_treated_supported = treated_supported_lookup[expanded_pixels]

    fanout_rows: dict[str, np.ndarray] = {
        "pixel_id": expanded_pixels.astype(np.int64, copy=False),
        "lon": lon_all[expanded_pixels].astype(np.float64, copy=False),
        "lat": lat_all[expanded_pixels].astype(np.float64, copy=False),
        "in_risk_set": expanded_in_risk.astype(bool, copy=False),
        "treated_phase5e": expanded_treated.astype(bool, copy=False),
        "treated_phase5e_supported": expanded_treated_supported.astype(bool, copy=False),
    }
    fanout_summary: dict[str, dict] = {}

    for ring in (1, 2, 3):
        name = f"ring{ring}"
        coef = ring_models[name].coefficients[f"{name}_excess"]
        mult, receiver_count, cooling = compute_fanout_from_weights(mats[name], coef)
        fanout_rows[f"{name}_fanout_multiplier"] = mult
        fanout_rows[f"{name}_fanout_receivers"] = receiver_count
        fanout_rows[f"{name}_cooling_per_0p1_ndvi"] = cooling

        fanout_summary[name] = {
            "coefficient": float(coef),
            "expanded_all": summarize_array(cooling),
            "risk_set": summarize_array(cooling[expanded_in_risk]),
            "treated_phase5e": summarize_array(cooling[expanded_treated]),
            "treated_phase5e_supported": summarize_array(cooling[expanded_treated_supported]),
            "receivers_risk_set": {
                "expanded_all": summarize_array(receiver_count.astype(np.float64)),
                "risk_set": summarize_array(receiver_count[expanded_in_risk].astype(np.float64)),
                "treated_phase5e": summarize_array(receiver_count[expanded_treated].astype(np.float64)),
                "treated_phase5e_supported": summarize_array(
                    receiver_count[expanded_treated_supported].astype(np.float64)
                ),
            },
        }

    decay_mult, decay_receiver_count, decay_cooling = compute_fanout_from_weights(
        mats["decay"], lag_model.coefficients["spill_excess_lag0"]
    )
    fanout_rows["decay_fanout_multiplier"] = decay_mult
    fanout_rows["decay_fanout_receivers"] = decay_receiver_count
    fanout_rows["decay_cooling_per_0p1_ndvi"] = decay_cooling

    fanout_summary["decay_contemporaneous"] = {
        "coefficient": float(lag_model.coefficients["spill_excess_lag0"]),
        "coefficient_ci95_tile_1000m": lag_model.ci95_tile["tile_1000m"]["spill_excess_lag0"],
        "coefficient_ci95_tile_2000m": lag_model.ci95_tile["tile_2000m"]["spill_excess_lag0"],
        "expanded_all": summarize_array(decay_cooling),
        "risk_set": summarize_array(decay_cooling[expanded_in_risk]),
        "treated_phase5e": summarize_array(decay_cooling[expanded_treated]),
        "treated_phase5e_supported": summarize_array(decay_cooling[expanded_treated_supported]),
        "receivers_risk_set": {
            "expanded_all": summarize_array(decay_receiver_count.astype(np.float64)),
            "risk_set": summarize_array(decay_receiver_count[expanded_in_risk].astype(np.float64)),
            "treated_phase5e": summarize_array(decay_receiver_count[expanded_treated].astype(np.float64)),
            "treated_phase5e_supported": summarize_array(
                decay_receiver_count[expanded_treated_supported].astype(np.float64)
            ),
        },
    }

    fanout_df = pd.DataFrame(fanout_rows)
    fanout_path = REPORT_DIR / f"phase6_fanout_footprint_{params.tag}.parquet"
    fanout_df.to_parquet(fanout_path, index=False)

    fanout_fig_path = FIGS_DIR / f"phase6_fanout_footprint_{params.tag}.png"
    plot_fanout(
        lon=fanout_df["lon"].to_numpy(dtype=np.float64, copy=False),
        lat=fanout_df["lat"].to_numpy(dtype=np.float64, copy=False),
        risk_mask=fanout_df["in_risk_set"].to_numpy(dtype=bool, copy=False),
        treated_mask=fanout_df["treated_phase5e_supported"].to_numpy(dtype=bool, copy=False),
        cooling_per_0p1=fanout_df["decay_cooling_per_0p1_ndvi"].to_numpy(dtype=np.float32, copy=False),
        out_path=fanout_fig_path,
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "params": asdict(params),
        "data": {
            "risk_set_pixels": int(risk_pixels.size),
            "expanded_neighbor_pixels": int(expanded_pixels.size),
            "grid_rows": int(grid.shape[0]),
            "grid_cols": int(grid.shape[1]),
            "dx_m": round(dx_m, 2),
            "dy_m": round(dy_m, 2),
        },
        "exposure_cache_meta": exposure_meta,
        "ring_models": {name: asdict(res) for name, res in ring_models.items()},
        "lag_model": asdict(lag_model),
        "fanout": fanout_summary,
        "artifacts": {
            "figure_path": str(fig_path),
            "expanded_ndvi_cache": str(expanded_ndvi_path),
            "fanout_parquet_path": str(fanout_path),
            "fanout_figure_path": str(fanout_fig_path),
        },
    }

    report_path = REPORT_DIR / f"phase6_spatial_spillovers_report_{params.tag}.json"
    report_path.write_text(json.dumps(report, indent=2))

    print("\n[Phase 6] Complete")
    print(f"  Figure: {fig_path}")
    print(f"  Fan-out figure: {fanout_fig_path}")
    print(f"  Fan-out parquet: {fanout_path}")
    print(f"  Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
