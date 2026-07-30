"""Embedding cosine similarity, chunked so 54k images fit in memory.

Perceptual hashing finds re-saves and small crops. It misses the case that
matters most here: the same leaf photographed twice, from a slightly different
angle or under different exposure. Those pairs are far apart in pixel space and
close in feature space, so the two detectors are complementary and the final
grouping is their union.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.dedup.pairs import check_size, encode

#: Rows per chunk of the similarity matrix. 2,048 x 54,306 float32 is ~440 MB,
#: which is comfortable and keeps the number of passes small.
DEFAULT_CHUNK_ROWS = 2_048


def cosine_pairs(
    n_images: int,
    vectors: np.ndarray,
    threshold: float,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> np.ndarray:
    """Encoded pairs whose cosine similarity is at least ``threshold``.

    Args:
        n_images: number of images, used for the pair encoding.
        vectors: ``(n, d)`` float32, **already L2-normalised**
            (``EmbeddingCache.normalised``), so a dot product is the cosine.
        threshold: minimum cosine similarity, in [-1, 1].
        chunk_rows: rows of the similarity matrix held at once.

    Returns:
        Sorted unique pair codes (see ``src.dedup.pairs``).

    Raises:
        TooManyPairsError: at a threshold loose enough that the "duplicate" set
            stops being a duplicate set. In this feature space a cut around 0.90
            can match a large fraction of all leaf images, so the guard fires
            rather than the machine swapping; the caller records the threshold
            as rejected.
    """
    if n_images != len(vectors):
        raise ValueError(f"{n_images} ids but {len(vectors)} vectors")
    if not -1.0 <= threshold <= 1.0:
        raise ValueError(f"cosine threshold must lie in [-1, 1], got {threshold}")

    matrix = np.ascontiguousarray(vectors, dtype=np.float32)
    blocks: list[np.ndarray] = []
    total = 0

    for start in range(0, n_images, chunk_rows):
        stop = min(start + chunk_rows, n_images)
        block = matrix[start:stop] @ matrix.T  # (rows, n)
        # Upper triangle only: the column index must exceed the global row
        # index, which also drops the self-similarity diagonal.
        rows, cols = np.nonzero(block >= threshold)
        global_rows = rows.astype(np.int64) + start
        keep = cols > global_rows
        if not keep.any():
            continue
        blocks.append(encode(global_rows[keep], cols[keep].astype(np.int64), n_images))
        total += int(keep.sum())
        check_size(total, f"cosine similarity at threshold {threshold}")

    if not blocks:
        return np.array([], dtype=np.int64)
    return np.unique(np.concatenate(blocks))


def similarity_quantiles(
    vectors: np.ndarray,
    quantiles: Sequence[float] = (0.5, 0.9, 0.99, 0.999, 0.9999),
    sample: int = 4_000,
    seed: int = 0,
) -> dict[float, float]:
    """Cosine-similarity quantiles over a random sample of pairs.

    Context for choosing a threshold: it says what "similar" looks like for
    unrelated images in this feature space, so the chosen cut can be reported
    as a quantile of the background distribution rather than a bare number.
    """
    rng = np.random.default_rng(seed)
    n = len(vectors)
    if n == 0:
        raise ValueError("no vectors")
    take = min(sample, n)
    rows = rng.choice(n, size=take, replace=False)
    block = np.ascontiguousarray(vectors[rows], dtype=np.float32)
    sims = block @ block.T
    upper = sims[np.triu_indices(take, k=1)]
    return {q: float(np.quantile(upper, q)) for q in quantiles}
