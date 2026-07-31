#!/usr/bin/env python3
"""Pre-render the experiment-3 background conditions.

``background_only`` and ``background_patch`` are derived images: a mask is
recovered from the segmented variant, then the leaf is zeroed or a leaf-free
patch is cropped. Building them costs far more than reading a JPEG, so they are
written once and cached rather than recomputed every epoch.

The experiment run does this on demand. Doing it ahead of time is useful because
it is CPU-bound while training is GPU-bound, so it can run alongside an
in-flight training job without competing for the bottleneck.

Reports the same drop counts the experiment does: images excluded for a
degenerate mask, and images with no leaf-free square large enough to crop.

Usage:
    python scripts/prepare_conditions.py
    python scripts/prepare_conditions.py --workers 4   # leave headroom
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.conditions import DERIVED, common_subset, materialise, write_reports  # noqa: E402
from src.pipeline import CONDITION_CACHE, load_index  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--threshold", type=int, default=12, help="background pixel threshold")
    args = parser.parse_args()

    index = load_index("plantvillage")
    print(f"materialising {len(DERIVED)} derived conditions over {len(index):,} images")

    frames = []
    reports = []
    for condition in DERIVED:
        started = time.time()
        frame, report = materialise(
            index, condition, CONDITION_CACHE, args.threshold, workers=args.workers
        )
        frames.append(frame)
        reports.append(report)
        print(
            f"  {condition:<18} {report.n_written:>6,}/{report.n_input:,} usable "
            f"(dropped {report.n_dropped_degenerate} degenerate, "
            f"{report.n_dropped_no_patch} without a background patch) "
            f"in {time.time() - started:.0f}s",
            flush=True,
        )
        if report.n_written:
            print(
                f"  {'':<18} leaf area p05/median/p95: "
                f"{report.leaf_fraction_p05:.3f} / {report.leaf_fraction_median:.3f} / "
                f"{report.leaf_fraction_p95:.3f}",
                flush=True,
            )

    shared = common_subset(frames)
    print(f"\ncommon subset across every condition: {len(shared):,} images")
    write_reports(reports, REPO_ROOT / "results" / "condition_reports.json")
    print("wrote results/condition_reports.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
