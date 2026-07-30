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
from multiprocessing import Pool
from pathlib import Path
from typing import Final

import imagehash
import numpy as np
from PIL import Image

from src.dedup.pairs import check_size, decode, encode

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


def phash_many(paths: Sequence[Path | str], workers: int = 6) -> np.ndarray:
    """Hash a list of images, returning a ``(n,)`` uint64 array in input order.

    Decoding 54k JPEGs is the bottleneck and it parallelises perfectly, so this
    fans out across processes. ``imap`` rather than ``imap_unordered``: the
    result has to stay aligned with the index.
    """
    if not paths:
        return np.array([], dtype=np.uint64)
    if workers <= 1:
        return np.fromiter((phash_image(p) for p in paths), dtype=np.uint64, count=len(paths))

    with Pool(processes=workers) as pool:
        hashed = pool.imap(phash_image, [str(p) for p in paths], chunksize=64)
        return np.fromiter(hashed, dtype=np.uint64, count=len(paths))


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise Hamming distance between two uint64 arrays."""
    xor = np.bitwise_xor(a.astype(np.uint64), b.astype(np.uint64))
    as_bytes = xor.view(np.uint8).reshape(*xor.shape, 8)
    return _POPCOUNT[as_bytes].sum(axis=-1).astype(np.int16)


def candidate_pairs(n_images: int, hashes: np.ndarray, threshold: int) -> np.ndarray:
    """Encoded pairs whose pHash distance is at most ``threshold``.

    Banded LSH generates candidates, then every candidate is verified exactly,
    so the result contains no false positives from the banding.

    Args:
        n_images: number of images, used for the pair encoding.
        hashes: ``(n,)`` uint64 perceptual hashes.
        threshold: maximum Hamming distance, at most ``MAX_EXACT_THRESHOLD``.
            Above that the banding stops being exhaustive and would start
            missing true pairs without saying so.

    Returns:
        Sorted unique pair codes (see ``src.dedup.pairs``).

    Raises:
        ValueError: if ``threshold`` exceeds what banding can guarantee.
        TooManyPairsError: if the candidate set is implausibly large.
    """
    if n_images != len(hashes):
        raise ValueError(f"{n_images} ids but {len(hashes)} hashes")
    if not 0 <= threshold <= MAX_EXACT_THRESHOLD:
        raise ValueError(
            f"threshold {threshold} outside [0, {MAX_EXACT_THRESHOLD}]; beyond that the "
            "band decomposition no longer guarantees every true pair is a candidate"
        )

    as_int = hashes.astype(np.uint64)
    blocks: list[np.ndarray] = []
    total = 0

    for band in range(N_BANDS):
        shifted = (as_int >> np.uint64(band * BAND_BITS)) & np.uint64((1 << BAND_BITS) - 1)
        buckets: dict[int, list[int]] = defaultdict(list)
        for position, key in enumerate(shifted.tolist()):
            buckets[key].append(position)

        for members in buckets.values():
            if len(members) < 2:
                continue
            positions = np.asarray(members, dtype=np.int64)
            left, right = np.triu_indices(len(positions), k=1)
            blocks.append(encode(positions[left], positions[right], n_images))
            total += len(left)
            check_size(total, f"pHash banding at threshold {threshold}")

    if not blocks:
        return np.array([], dtype=np.int64)

    codes = np.unique(np.concatenate(blocks))
    left, right = decode(codes, n_images)
    return codes[hamming(as_int[left], as_int[right]) <= threshold]
