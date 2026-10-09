from __future__ import annotations

import csv
import importlib.util
import json
import os
import py_compile
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault(
    "MPLCONFIGDIR", str(ROOT / "reports" / "cache" / "matplotlib-tests")
)
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


class ReleaseSmokeTests(unittest.TestCase):
    def test_all_scripts_compile(self) -> None:
        for path in sorted(SCRIPTS.glob("*.py")):
            py_compile.compile(str(path), doraise=True)

    def test_portable_output_paths(self) -> None:
        import revision_paths

        self.assertEqual(revision_paths.REPO_DIR, ROOT)
        self.assertEqual(
            revision_paths.SUBMISSION_GENERATED_DIR,
            ROOT / "reports" / "generated_tex",
        )
        self.assertNotIn("paper", revision_paths.SUBMISSION_GENERATED_DIR.parts)

    def test_smoothing_and_event_timing(self) -> None:
        import phase5e_event_study_extensive as event

        values = np.asarray([[0.1, 0.1, 0.4, 0.4, 0.4]], dtype=np.float32)
        trailing = event.trailing_mean(values, 3)
        self.assertTrue(np.isnan(trailing[0, 0]))
        self.assertAlmostEqual(float(trailing[0, 2]), 0.2, places=6)
        above = np.isfinite(trailing) & (trailing > 0.2)
        first = event.first_sustained_run(above, 1, pre_window=0, pre_max_above=0)
        self.assertEqual(int(first[0]), 3)

    def test_synthetic_fixture_schema(self) -> None:
        fixture = ROOT / "tests" / "fixtures" / "synthetic_panel.csv"
        with fixture.open(newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
        self.assertEqual(len(rows), 6)
        self.assertEqual(
            reader.fieldnames,
            [
                "pixel_id", "year", "month", "ndvi", "lst", "month_of_year",
                "season", "year_month", "lon", "lat",
            ],
        )

    def test_provenance_metadata(self) -> None:
        path = ROOT / "data" / "provenance" / "operator_grid_metadata.json"
        metadata = json.loads(path.read_text())
        self.assertEqual(metadata["crs"], "EPSG:4326")
        self.assertEqual(metadata["width_pixels"], 2742)
        self.assertEqual(metadata["height_pixels"], 3460)
        self.assertEqual(len(metadata["source_archive_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
