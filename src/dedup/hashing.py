"""Perceptual hashing and near-duplicate candidate generation.

A perceptual hash catches the duplicates that are literally the same photograph
re-saved, rotated, or lightly re-cropped — which is most of what PlantVillage
contains, since the same leaf was photographed repeatedly. Embedding similarity
(``src.dedup.similarity``) catches the rest.

Two sizing decisions, both forced by scale:

**256-bit hashes, not 64.** Comparing 54,306 hashes pairwise is 1.5 billion
comparisons, so candidates come from banded LSH. With 64-bit hashes the bands
are only 8 bits wide, every band value collides with roughly 200 images by
chance alone, and the *candidate* set reaches 60 million before a single true
duplicate is confirmed. A 16x16 DCT hash gives 256 bits, so bands stay wide
enough that a collision means something.

**Bands sized to the threshold.** To guarantee that no true pair is missed,
``threshold + 1`` bands suffice: at most ``threshold`` bands can contain a
differing bit, so at least one band must match exactly. Using more bands than
that costs candidates for nothing.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from multiprocessing import Pool
from pathlib import Path
from typing import Final

import imagehash
import numpy as np
from PIL import Image

from src.dedup.pairs import check_size, decode, encode

#: 16x16 DCT hash. See the module docstring for why not 8x8.
HASH_SIDE: Final[int] = 16
HASH_BITS: Final[int] = HASH_SIDE * HASH_SIDE
HASH_BYTES: Final[int] = HASH_BITS // 8

#: Beyond this the bands are a single byte and the banding stops paying for
#: itself. It is far above any threshold that means "near-duplicate" on a
#: 256-bit hash.
MAX_EXACT_THRESHOLD: Final[int] = HASH_BYTES - 1

_POPCOUNT: Final[np.ndarray] = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def phash_image(path: Path | str) -> np.ndarray:
    """Perceptual hash of one image, as ``(HASH_BYTES,)`` uint8."""
    with Image.open(path) as img:
        digest = imagehash.phash(img.convert("RGB"), hash_size=HASH_SIDE)
    return np.packbits(digest.hash.flatten())


def phash_many(paths: Sequence[Path | str], workers: int = 6) -> np.ndarray:
    """Hash a list of images, returning ``(n, HASH_BYTES)`` uint8 in input order.

    Decoding 54k JPEGs is the bottleneck and it parallelises perfectly, so this
    fans out across processes. ``imap`` rather than ``imap_unordered``: the
    result has to stay aligned with the index.
    """
    if not paths:
        return np.empty((0, HASH_BYTES), dtype=np.uint8)
    if workers <= 1:
        return np.stack([phash_image(p) for p in paths])

    with Pool(processes=workers) as pool:
        return np.stack(list(pool.imap(phash_image, [str(p) for p in paths], chunksize=64)))


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Hamming distance between two ``(n, HASH_BYTES)`` uint8 arrays."""
    distances: np.ndarray = _POPCOUNT[np.bitwise_xor(a, b)].sum(axis=-1).astype(np.int32)
    return distances


def band_count(threshold: int) -> int:
    """Bands needed to guarantee every true pair becomes a candidate."""
    return max(1, threshold + 1)


def candidate_pairs(n_images: int, hashes: np.ndarray, threshold: int) -> np.ndarray:
    """Encoded pairs whose perceptual-hash distance is at most ``threshold``.

    Banded LSH generates candidates, then every candidate is verified exactly,
    so the result contains no false positives from the banding — and, by the
    pigeonhole argument in the module docstring, no false negatives either.

    Args:
        n_images: number of images, used for the pair encoding.
        hashes: ``(n, HASH_BYTES)`` uint8 hashes from :func:`phash_many`.
        threshold: maximum Hamming distance over 256 bits.

    Returns:
        Sorted unique pair codes (see ``src.dedup.pairs``).

    Raises:
        ValueError: on a shape mismatch or an out-of-range threshold.
        TooManyPairsError: if the candidate set is implausibly large.
    """
    if hashes.ndim != 2 or hashes.shape[1] != HASH_BYTES:
        raise ValueError(f"expected (n, {HASH_BYTES}) uint8 hashes, got {hashes.shape}")
    if n_images != len(hashes):
        raise ValueError(f"{n_images} ids but {len(hashes)} hashes")
    if not 0 <= threshold <= MAX_EXACT_THRESHOLD:
        raise ValueError(
            f"threshold {threshold} outside [0, {MAX_EXACT_THRESHOLD}]; beyond that the "
            "band decomposition no longer guarantees every true pair is a candidate"
        )

    n_bands = band_count(threshold)
    width = HASH_BYTES // n_bands  # trailing bytes fall outside every band, which is safe
    contiguous = np.ascontiguousarray(hashes)

    blocks: list[np.ndarray] = []
    total = 0
    for band in range(n_bands):
        start = band * width
        segment = contiguous[:, start : start + width]
        buckets: dict[bytes, list[int]] = defaultdict(list)
        for position, key in enumerate(segment.tobytes()[i : i + width] for i in
                                       range(0, segment.size, width)):
            buckets[key].append(position)

        for members in buckets.values():
            if len(members) < 2:
                continue
            positions = np.asarray(members, dtype=np.int64)
            left, right = np.triu_indices(len(positions), k=1)
            blocks.append(encode(positions[left], positions[right], n_images))
            total += len(left)
            check_size(total, f"perceptual-hash banding at threshold {threshold}")

    if not blocks:
        return np.array([], dtype=np.int64)

    codes = np.unique(np.concatenate(blocks))
    left_idx, right_idx = decode(codes, n_images)
    return codes[hamming(contiguous[left_idx], contiguous[right_idx]) <= threshold]
