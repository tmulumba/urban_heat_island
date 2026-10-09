"""Portable paths for the article replication package."""

from pathlib import Path


REPO_DIR = Path(__file__).resolve().parent.parent
SUBMISSION_DIR = REPO_DIR / "reports"
SUBMISSION_GENERATED_DIR = REPO_DIR / "reports" / "generated_tex"
SUBMISSION_FIGS_DIR = REPO_DIR / "reports" / "Figs"
REVISION_REPORT_DIR = REPO_DIR / "reports" / "urban_climate_revision"
