"""Perceptual hashing and near-duplicate candidate generation.

A 64-bit pHash catches the duplicates that are literally the same photograph
re-saved, rotated, or lightly re-cropped — which is most of what PlantVillage
contains, since the same leaf was photographed repeatedly. Embedding similarity
(``src.dedup.similarity``) catches the rest.

Comparing 54,306 hashes pairwise is 1.5 billion comparisons, so candidates come
from banded LSH first and only candidates get an exact Hamming distance.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import imagehash
import numpy as np
from PIL import Image

HASH_BITS: Final[int] = 64
#: 8 bands of 8 bits. By the pigeonhole principle two hashes within Hamming
#: distance 7 must agree exactly on at least one band, so banding is exact —
#: not merely probable — for any threshold we would plausibly use.
N_BANDS: Final[int] = 8
BAND_BITS: Final[int] = HASH_BITS // N_BANDS
MAX_EXACT_THRESHOLD: Final[int] = N_BANDS - 1

_POPCOUNT: Final[np.ndarray] = np.array(
    [bin(i).count("1") for i in range(256)], dtype=np.uint8
)


def phash_image(path: Path | str, hash_size: int = 8) -> np.uint64:
    """64-bit perceptual hash of one image."""
    with Image.open(path) as img:
        digest = imagehash.phash(img.convert("RGB"), hash_size=hash_size)
    bits = digest.hash.flatten()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def phash_many(paths: Sequence[Path | str]) -> np.ndarray:
    """Hash a list of images, returning a ``(n,)`` uint64 array."""
    return np.fromiter((phash_image(p) for p in paths), dtype=np.uint64, count=len(paths))


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise Hamming distance between two uint64 arrays."""
    xor = np.bitwise_xor(a.astype(np.uint64), b.astype(np.uint64))
    as_bytes = xor.view(np.uint8).reshape(*xor.shape, 8)
    return _POPCOUNT[as_bytes].sum(axis=-1).astype(np.int16)


def candidate_pairs(
    image_ids: Sequence[str], hashes: np.ndarray, threshold: int
) -> list[tuple[str, str]]:
    """Pairs whose pHash distance is at most ``threshold``.

    Banded LSH generates candidates, then every candidate is verified exactly,
    so the result contains no false positives from the banding.

    Args:
        image_ids: ids aligned with ``hashes``.
        hashes: ``(n,)`` uint64 perceptual hashes.
        threshold: maximum Hamming distance, at most ``MAX_EXACT_THRESHOLD``.
            Above that the banding stops being exhaustive and would start
            missing true pairs without saying so.

    Returns:
        Sorted, de-duplicated ``(id_a, id_b)`` pairs with ``id_a < id_b``.

    Raises:
        ValueError: if ``threshold`` exceeds what banding can guarantee.
    """
    if len(image_ids) != len(hashes):
        raise ValueError(f"{len(image_ids)} ids but {len(hashes)} hashes")
    if not 0 <= threshold <= MAX_EXACT_THRESHOLD:
        raise ValueError(
            f"threshold {threshold} outside [0, {MAX_EXACT_THRESHOLD}]; beyond that the "
            "band decomposition no longer guarantees every true pair is a candidate"
        )

    buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(N_BANDS)]
    as_int = hashes.astype(np.uint64)
    for band in range(N_BANDS):
        shifted = (as_int >> np.uint64(band * BAND_BITS)) & np.uint64((1 << BAND_BITS) - 1)
        for position, key in enumerate(shifted.tolist()):
            buckets[band][key].append(position)

    seen: set[tuple[int, int]] = set()
    for band_buckets in buckets:
        for members in band_buckets.values():
            if len(members) < 2:
                continue
            for i, left in enumerate(members):
                for right in members[i + 1 :]:
                    seen.add((left, right) if left < right else (right, left))

    if not seen:
        return []

    pairs_array = np.fromiter(
        (v for pair in sorted(seen) for v in pair), dtype=np.int64, count=2 * len(seen)
    ).reshape(-1, 2)
    distances = hamming(as_int[pairs_array[:, 0]], as_int[pairs_array[:, 1]])
    kept = pairs_array[distances <= threshold]

    def as_pair(a: int, b: int) -> tuple[str, str]:
        left, right = image_ids[a], image_ids[b]
        return (left, right) if left < right else (right, left)

    return sorted(as_pair(a, b) for a, b in kept.tolist())
