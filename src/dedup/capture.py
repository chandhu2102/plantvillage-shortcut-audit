"""Recover capture runs: which images are photographs of the same leaf.

PlantVillage's duplicates are not near-duplicate *images*. Inspecting the
published leaf grouping shows that a leaf identity is typically four separate
photographs, mean absolute pixel difference around 20-40 of 255, taken with the
leaf slightly repositioned between frames. Perceptual hashing therefore finds
essentially none of them (21 pairs across 54,305 images at any threshold we
would use), and raw embedding cosine cannot separate them from other leaves of
the same class shot in the same session — at cosine 0.93 its pair precision
against the published map is 0.089.

What does separate them is the capture order. Filenames end in a source-photo
counter — ``FREC_Scab 2912`` through ``FREC_Scab 2915`` are the four frames of
one apple-scab leaf — so the images arrive as a sequence, and a leaf is a *run*
of consecutive frames within it.

So this module segments rather than clusters. Sorting each class's sequence by
counter and cutting where either the counter jumps or consecutive frames stop
looking alike recovers the published grouping at an adjusted Rand index of about
0.56, against 0.12 for embedding similarity alone. Transitive clustering cannot
do this: consecutive leaves are adjacent in the sequence, so closure chains
thousands of images into one group.

0.56 is a real signal and not ground truth. Where the published map covers an
image, the map wins; this fills the quarter of the dataset it does not reach.
See ``src.pipeline.build_grouping``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

#: Frames of one leaf are consecutive, so a jump in the counter always ends a
#: run. Kept fixed rather than searched: it follows from the file naming, not
#: from any property of the images.
MAX_COUNTER_GAP: Final[int] = 1

#: Hard ceiling on run length. Without it a long stretch of visually similar
#: frames merges several leaves; the published grouping's modal run is 4 and its
#: tail is long, so 8 cuts the chaining without truncating typical runs.
DEFAULT_MAX_RUN: Final[int] = 8

_TRAILING_NUMBER = re.compile(r"(\d+)\s*$")


@dataclass(frozen=True, slots=True)
class CaptureKey:
    """Where an image sits in the capture sequence."""

    prefix: str  # session code, e.g. "FREC_Scab"
    counter: int  # frame number within that session


def capture_key(join_key: str) -> CaptureKey | None:
    """Parse ``<uuid>___FREC_Scab 2912`` into ``("FREC_Scab", 2912)``.

    Returns None when the name carries no trailing counter, in which case the
    image cannot be placed in a sequence and stays a singleton.
    """
    tail = join_key.split("___")[-1].strip()
    match = _TRAILING_NUMBER.search(tail)
    if match is None:
        return None
    return CaptureKey(prefix=tail[: match.start()].strip(), counter=int(match.group(1)))


def segment_capture_runs(
    index: pd.DataFrame,
    normalised_vectors: np.ndarray,
    similarity_cut: float,
    max_run: int = DEFAULT_MAX_RUN,
) -> pd.Series:
    """Assign each image a capture-run id.

    Within one class and session code, images are ordered by counter and a new
    run starts whenever the counter jumps, consecutive frames fall below
    ``similarity_cut``, or the run reaches ``max_run``.

    Args:
        index: rows with ``image_id``, ``label`` and ``join_key``.
        normalised_vectors: L2-normalised embeddings aligned with ``index`` rows.
        similarity_cut: cosine below which consecutive frames are taken to be
            different leaves. Selected on validation only.
        max_run: hard ceiling on run length.

    Returns:
        Series of run ids indexed by ``image_id``.
    """
    if len(index) != len(normalised_vectors):
        raise ValueError(f"{len(index)} rows but {len(normalised_vectors)} vectors")
    if not 0.0 <= similarity_cut <= 1.0:
        raise ValueError(f"similarity_cut must lie in [0, 1], got {similarity_cut}")
    if max_run < 2:
        raise ValueError(f"max_run must be at least 2, got {max_run}")

    keys = [capture_key(str(k)) for k in index["join_key"].astype(str)]
    frame = pd.DataFrame(
        {
            "position": np.arange(len(index)),
            "label": index["label"].astype(str).to_numpy(),
            "prefix": [k.prefix if k else None for k in keys],
            "counter": [k.counter if k else -1 for k in keys],
        }
    )

    run_ids = np.empty(len(index), dtype=object)
    next_run = 0

    # Images with no counter cannot be sequenced; each is its own run.
    unsequenced = frame["prefix"].isna().to_numpy()
    for position in frame.loc[unsequenced, "position"]:
        run_ids[position] = f"run{next_run}"
        next_run += 1

    for _, rows in frame[~unsequenced].groupby(["label", "prefix"], sort=True):
        ordered = rows.sort_values("counter")
        positions = ordered["position"].to_numpy()
        counters = ordered["counter"].to_numpy()

        length = 0
        for i, position in enumerate(positions):
            if i and _starts_new_run(
                counters[i] - counters[i - 1],
                float(normalised_vectors[positions[i - 1]] @ normalised_vectors[position]),
                length,
                similarity_cut,
                max_run,
            ):
                next_run += 1
                length = 0
            run_ids[position] = f"run{next_run}"
            length += 1
        next_run += 1

    return pd.Series(run_ids, index=index["image_id"].astype(str), name="capture_run")


def _starts_new_run(
    counter_gap: int, similarity: float, run_length: int, similarity_cut: float, max_run: int
) -> bool:
    return counter_gap > MAX_COUNTER_GAP or similarity < similarity_cut or run_length >= max_run


def runs_to_pairs(runs: pd.Series) -> list[tuple[str, str]]:
    """Every within-run pair, as image-id tuples."""
    pairs: list[tuple[str, str]] = []
    for _, members in runs.groupby(runs):
        ids = sorted(members.index.astype(str))
        pairs.extend((a, b) for i, a in enumerate(ids) for b in ids[i + 1 :])
    return pairs
