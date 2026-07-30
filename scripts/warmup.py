#!/usr/bin/env python3
"""Precompute the shared artifacts every experiment needs.

Indexes, perceptual hashes, embeddings and duplicate groups for both datasets.
Nothing here is specific to one experiment; running it first means the
experiment runs themselves start immediately rather than each waiting on the
same 54k-image feature pass.

Safe to re-run: everything is cached and only missing pieces are computed.

Usage:
    python scripts/warmup.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import load_dataset, load_grouping  # noqa: E402


def main() -> int:
    for name in ("plantvillage", "plantdoc"):
        started = time.time()
        dataset = load_dataset(name)
        print(
            f"{name}: {len(dataset.index):,} images indexed, hashed and embedded "
            f"in {time.time() - started:.0f}s",
            flush=True,
        )

        started = time.time()
        grouping = load_grouping(dataset)
        print(
            f"{name}: {grouping.n_pairs:,} duplicate pairs -> "
            f"{grouping.groups.nunique():,} groups "
            f"(capture-run cut {grouping.choice.similarity_cut}) "
            f"in {time.time() - started:.0f}s",
            flush=True,
        )
        print(f"   detectors: {grouping.detector_breakdown}", flush=True)
        score = grouping.choice.validation_score
        if score.n_true:
            print(
                f"   validation fit vs leaf map: ARI {grouping.choice.validation_ari:.3f}, "
                f"pair precision {score.precision:.3f}, recall {score.recall:.3f}, "
                f"F1 {score.f1:.3f} over {score.n_true:,} true pairs",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
