#!/usr/bin/env python3
"""Build the alternative treatment clocks from one common risk-set cache.

The script writes first-entry, retrospectively confirmed sustained-run onset,
and sustained-run confirmation dates for trailing 3-/5-month NDVI smoothing.
It also reproduces the submitted centered-3 sustained-onset clock so that the
raw-LST levels benchmark can be revalidated under the strengthened estimator.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from phase5e_event_study_extensive import centered_mean, first_sustained_run, trailing_mean
from phase5e_wp4_group_time_event_study import (
    REPORT_DIR,
    START_TIME_IDX,
    find_riskset_cache_meta,
    load_riskset,
)
from revision_paths import REVISION_REPORT_DIR


THRESHOLD = 0.2
MIN_GREEN_MONTHS = 3
PRE_WINDOW = 12
PRE_MAX_ABOVE = 0
PERSISTENCE_MONTHS = 12


def save_timing(tag: str, pixel_ids: np.ndarray, relative_t0: np.ndarray) -> Path:
    absolute_t0 = np.where(relative_t0 >= 0, relative_t0 + START_TIME_IDX, -1).astype(
        np.int64
    )
    path = REPORT_DIR / f"phase5e_treatment_times_extensive_{tag}.parquet"
    pq.write_table(
        pa.table(
            {
                "pixel_id": pa.array(pixel_ids.astype(np.int64, copy=False)),
                "t0_time_idx": pa.array(absolute_t0),
            }
        ),
        path,
    )
    return path


def comparison(existing_tag: str, candidate: np.ndarray, pixel_ids: np.ndarray) -> dict:
    path = REPORT_DIR / f"phase5e_treatment_times_extensive_{existing_tag}.parquet"
    if not path.exists():
        return {"existing_tag": existing_tag, "exists": False}
    table = pq.read_table(path, columns=["pixel_id", "t0_time_idx"])
    existing_pid = table["pixel_id"].to_numpy().astype(np.int64, copy=False)
    existing_abs = table["t0_time_idx"].to_numpy().astype(np.int64, copy=False)
    if not np.array_equal(existing_pid, pixel_ids):
        order = np.argsort(existing_pid)
        pos = np.searchsorted(existing_pid[order], pixel_ids)
        existing_abs = existing_abs[order][pos]
    existing = np.where(existing_abs >= 0, existing_abs - START_TIME_IDX, -1)
    common = (existing >= 0) & (candidate >= 0)
    return {
        "existing_tag": existing_tag,
        "exists": True,
        "existing_treated": int((existing >= 0).sum()),
        "candidate_treated": int((candidate >= 0).sum()),
        "common_treated": int(common.sum()),
        "timing_disagreements_among_common": int((existing[common] != candidate[common]).sum()),
        "exact_same_vector": bool(np.array_equal(existing, candidate)),
    }


def main() -> int:
    meta = find_riskset_cache_meta(
        Path(REPORT_DIR / "cache" / "phase5e"), THRESHOLD, MIN_GREEN_MONTHS
    )
    pixel_ids, ndvi, _ = load_riskset(meta)
    variants: dict[str, dict] = {}
    clock_vectors: dict[str, np.ndarray] = {}

    definitions = [
        ("trailing3", "trailing_mean", 3),
        ("trailing5", "trailing_mean", 5),
        ("centered3", "centered_mean", 3),
    ]
    for short, smooth_type, window in definitions:
        smoothed = trailing_mean(ndvi, window) if smooth_type == "trailing_mean" else centered_mean(ndvi, window)
        above = (smoothed > THRESHOLD) & np.isfinite(smoothed)
        del smoothed

        first_entry = first_sustained_run(
            above,
            1,
            pre_window=PRE_WINDOW,
            pre_max_above=PRE_MAX_ABOVE,
        )
        sustained_onset = first_sustained_run(
            above,
            PERSISTENCE_MONTHS,
            pre_window=PRE_WINDOW,
            pre_max_above=PRE_MAX_ABOVE,
        )
        confirmation = np.where(
            sustained_onset >= 0, sustained_onset + PERSISTENCE_MONTHS - 1, -1
        ).astype(np.int32)

        clocks = {
            "first_entry": first_entry,
            "sustained_onset": sustained_onset,
            "sustained_confirmation": confirmation,
        }
        variants[short] = {
            "smooth_type": smooth_type,
            "smooth_window": window,
            "clocks": {},
        }
        for clock_name, clock in clocks.items():
            tag = f"wp4b_{short}_{clock_name}"
            path = save_timing(tag, pixel_ids, clock)
            clock_vectors[tag] = clock.copy()
            variants[short]["clocks"][clock_name] = {
                "tag": tag,
                "treated": int((clock >= 0).sum()),
                "path": str(path),
            }

        del above

    comparisons = {
        "trailing3_first_entry": comparison(
            "wp3_timing_trailing_entry",
            clock_vectors["wp4b_trailing3_first_entry"],
            pixel_ids,
        ),
        "trailing3_sustained_onset": comparison(
            "wp3_timing_trailing_persistent_start",
            clock_vectors["wp4b_trailing3_sustained_onset"],
            pixel_ids,
        ),
        "trailing5_sustained_onset": comparison(
            "step4c_trailing5_min200",
            clock_vectors["wp4b_trailing5_sustained_onset"],
            pixel_ids,
        ),
        "centered3_sustained_onset": comparison(
            "final",
            clock_vectors["wp4b_centered3_sustained_onset"],
            pixel_ids,
        ),
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "analysis": "alternative treatment-clock construction",
        "risk_set_pixels": int(pixel_ids.size),
        "ndvi_threshold": THRESHOLD,
        "clean_pre_months": PRE_WINDOW,
        "persistence_months": PERSISTENCE_MONTHS,
        "definitions": {
            "first_entry": "First qualifying threshold entry; no future persistence selection.",
            "sustained_onset": "Onset of a retrospectively confirmed 12-month run.",
            "sustained_confirmation": "Last month of the first confirmed 12-month run; no post-confirmation information is used to establish the event.",
        },
        "variants": variants,
        "comparisons_to_existing_files": comparisons,
    }
    REVISION_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REVISION_REPORT_DIR / "wp4_timing_variants.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {report_path}")
    for short, details in variants.items():
        counts = details["clocks"]
        print(
            f"{short}: first={counts['first_entry']['treated']:,}; "
            f"sustained={counts['sustained_onset']['treated']:,}; "
            f"confirmed={counts['sustained_confirmation']['treated']:,}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
