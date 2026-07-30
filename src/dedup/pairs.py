"""Compact representation for near-duplicate pairs.

At a loose similarity threshold, 54,306 images can produce tens of millions of
candidate pairs. Held as Python tuples of strings that is several gigabytes and
minutes of allocation; held as a sorted ``int64`` array it is a few hundred
megabytes and set operations become vectorised.

A pair ``(a, b)`` with ``a < b`` over ``n`` images encodes as ``a * n + b``. For
``n = 54,306`` the largest code is about 2.9e9, comfortably inside int64.

Everything internal to the dedup stage works in this encoding. Image ids appear
only at the boundary, where groups are built.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

#: A run that produces more candidate pairs than this is not detecting
#: duplicates, it is merging the dataset. Callers catch this and record the
#: threshold as rejected rather than letting it exhaust memory.
MAX_PAIRS = 60_000_000


class TooManyPairsError(RuntimeError):
    """A threshold so loose that the pair set stops being meaningful."""


def encode(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """Encode index pairs, normalising each so the smaller index comes first."""
    low = np.minimum(a, b).astype(np.int64)
    high = np.maximum(a, b).astype(np.int64)
    codes: np.ndarray = low * np.int64(n) + high
    return codes


def decode(codes: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`encode`."""
    return (codes // n).astype(np.int64), (codes % n).astype(np.int64)


def to_string_pairs(codes: np.ndarray, image_ids: Sequence[str]) -> list[tuple[str, str]]:
    """Turn codes back into ``(id_a, id_b)`` tuples, for grouping and reporting."""
    left, right = decode(np.asarray(codes, dtype=np.int64), len(image_ids))
    return [
        (image_ids[a], image_ids[b])
        for a, b in zip(left.tolist(), right.tolist(), strict=True)
    ]


def union(*code_arrays: np.ndarray) -> np.ndarray:
    """Sorted union of several code arrays."""
    if not code_arrays:
        return np.array([], dtype=np.int64)
    merged: np.ndarray = np.unique(
        np.concatenate([np.asarray(c, dtype=np.int64) for c in code_arrays])
    )
    return merged


def check_size(count: int, what: str) -> None:
    if count > MAX_PAIRS:
        raise TooManyPairsError(
            f"{what} produced {count:,} pairs, above the {MAX_PAIRS:,} ceiling; "
            "the threshold is too loose to be a duplicate detector"
        )
