#!/usr/bin/env python3
"""Replot the submitted-clock diagnostics with a visible LST contrast panel.

This is a presentation-only WP11 step. It reads the machine-readable output of
the original Phase 5e validation run and preserves its NDVI and group-specific
LST trajectories. The third panel shows their pointwise treated-minus-control
difference, which was visually obscured by the common seasonal cycle in the
submitted two-panel figure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "reports" / "phase5e_pretrends_validation_summary_final.json"
DEFAULT_OUTPUT = ROOT / "reports" / "Figs" / "wp11_submitted_clock_diagnostics.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def values(series: list[float | None]) -> np.ndarray:
    return np.asarray([np.nan if value is None else value for value in series], dtype=float)


def main() -> int:
    args = parse_args()
    with args.input.open("r", encoding="utf-8") as stream:
        report = json.load(stream)

    design = report["design"]
    trajectory = report["trajectories"]
    k = np.asarray(trajectory["k"], dtype=int)
    ndvi_treated = values(trajectory["ndvi_treated_mean"])
    ndvi_control = values(trajectory["ndvi_controls_mean"])
    dlst_treated = values(trajectory["dlst_treated_mean"])
    dlst_control = values(trajectory["dlst_controls_mean"])
    contrast = dlst_treated - dlst_control

    treated_color = "#2A7F9E"
    control_color = "#E68600"
    contrast_color = "#7A3E65"
    grid_color = "#B8B8B8"

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10.2, 9.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.0, 0.85], "hspace": 0.12},
    )
    fig.suptitle("Centered-clock event-time diagnostics", fontsize=15, y=0.985)

    axes[0].plot(k, ndvi_treated, label="Treated", color=treated_color, linewidth=2.1)
    axes[0].plot(
        k,
        ndvi_control,
        label="Not-yet-treated control",
        color=control_color,
        linewidth=2.1,
    )
    axes[0].axhline(
        float(design["ndvi_threshold"]),
        color="#707070",
        linestyle="--",
        linewidth=1.1,
        label="NDVI threshold",
    )
    axes[0].set_ylabel("Smoothed NDVI")
    axes[0].set_title("A. NDVI levels", loc="left", fontsize=11)
    axes[0].legend(frameon=False, ncols=3, fontsize=9, loc="upper left")

    axes[1].plot(k, dlst_treated, label="Treated", color=treated_color, linewidth=2.1)
    axes[1].plot(k, dlst_control, label="Not-yet-treated control", color=control_color, linewidth=2.1)
    axes[1].axhline(0, color="#707070", linestyle="--", linewidth=1.0)
    axes[1].set_ylabel(r"Group $\Delta$LST ($^{\circ}$C)")
    axes[1].set_title("B. Group paths relative to event month -1", loc="left", fontsize=11)

    axes[2].plot(
        k,
        contrast,
        color=contrast_color,
        linewidth=2.2,
        marker="o",
        markersize=3.4,
    )
    axes[2].axhline(0, color="#707070", linestyle="--", linewidth=1.0)
    axes[2].set_ylabel(r"Treated $-$ control ($^{\circ}$C)")
    axes[2].set_xlabel("Event time (months relative to sustained-run onset)")
    axes[2].set_title("C. Treated-minus-control contrast", loc="left", fontsize=11)

    for axis in axes:
        axis.axvline(0, color="#252525", linestyle=":", linewidth=1.2)
        axis.grid(True, color=grid_color, alpha=0.32, linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=9)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
