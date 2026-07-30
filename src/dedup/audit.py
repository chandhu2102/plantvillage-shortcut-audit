"""Near-duplicate audit: choose thresholds, build groups, report agreement.

The thresholds are chosen on the validation split only, scored against
``leaf-map.json`` — the leaf-identity map published alongside PlantVillage.
Using it this way is deliberate and limited:

* it is *pseudo*-ground-truth. It covers about three quarters of the files and
  misses several classes entirely, and its provenance is not documented;
* so it selects thresholds and cross-checks the result, and never defines the
  splits themselves. If our clustering and the map disagree, that disagreement
  is reported rather than resolved by tuning.

Everything here works on pairs. Two images are a duplicate pair if either
detector fires; groups are the transitive closure (``src.data.splits``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.dedup.hashing import MAX_EXACT_THRESHOLD, candidate_pairs
from src.dedup.similarity import cosine_pairs

Pair = tuple[str, str]

DEFAULT_HAMMING_GRID: tuple[int, ...] = (0, 2, 4, 6, 7)
DEFAULT_COSINE_GRID: tuple[float, ...] = (0.90, 0.93, 0.95, 0.97, 0.98, 0.99)


def normalise_pair(a: str, b: str) -> Pair:
    return (a, b) if a < b else (b, a)


def leaf_map_pairs(index: pd.DataFrame) -> set[Pair]:
    """All same-leaf pairs implied by ``leaf_id``, over rows that have one.

    Rows without a resolved ``leaf_id`` contribute nothing — they are unknown,
    not known-negative, which is why scoring below is restricted to the covered
    subset.
    """
    covered = index[index["leaf_id"].notna()]
    pairs: set[Pair] = set()
    for _, rows in covered.groupby("leaf_id"):
        ids = sorted(rows["image_id"].astype(str))
        pairs.update(combinations(ids, 2))
    return pairs


@dataclass(frozen=True, slots=True)
class PairScore:
    """Agreement between predicted pairs and the leaf map, on covered images."""

    precision: float
    recall: float
    f1: float
    n_predicted: int
    n_true: int
    n_scorable: int  # predicted pairs where both images have a leaf_id

    def as_dict(self) -> dict[str, float | int]:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "n_predicted": self.n_predicted,
            "n_true": self.n_true,
            "n_scorable": self.n_scorable,
        }


def score_pairs(predicted: Iterable[Pair], truth: set[Pair], covered_ids: set[str]) -> PairScore:
    """Precision/recall of ``predicted`` against ``truth``.

    Only pairs whose *both* endpoints carry a leaf id can be judged, so
    precision is computed over that subset. Predicted pairs involving an
    uncovered image are counted in ``n_predicted`` but excluded from scoring:
    calling them false positives would penalise the detector for the map's
    incompleteness.
    """
    predicted_set = {normalise_pair(*p) for p in predicted}
    scorable = {p for p in predicted_set if p[0] in covered_ids and p[1] in covered_ids}

    true_positives = len(scorable & truth)
    precision = true_positives / len(scorable) if scorable else 0.0
    recall = true_positives / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return PairScore(
        precision=precision,
        recall=recall,
        f1=f1,
        n_predicted=len(predicted_set),
        n_true=len(truth),
        n_scorable=len(scorable),
    )


@dataclass(frozen=True, slots=True)
class ThresholdChoice:
    """The selected thresholds and the grid that justified them."""

    hamming: int
    cosine: float
    validation_score: PairScore
    grid: list[dict[str, float | int]] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "hamming": self.hamming,
            "cosine": self.cosine,
            "validation": self.validation_score.as_dict(),
            "grid": self.grid,
        }


def select_thresholds(
    val_index: pd.DataFrame,
    hashes: np.ndarray,
    normalised_vectors: np.ndarray,
    hamming_grid: Sequence[int] = DEFAULT_HAMMING_GRID,
    cosine_grid: Sequence[float] = DEFAULT_COSINE_GRID,
) -> ThresholdChoice:
    """Pick ``(hamming, cosine)`` maximising pair-F1 against the leaf map.

    Runs on the validation split only. The full grid is returned alongside the
    winner so the sensitivity of the choice is visible in results/ rather than
    hidden behind a single number.

    Args:
        val_index: validation rows, with ``image_id`` and ``leaf_id``.
        hashes: pHashes aligned with ``val_index`` rows.
        normalised_vectors: L2-normalised embeddings aligned with ``val_index``.

    Raises:
        ValueError: if the validation split has no leaf-map coverage at all, in
            which case thresholds cannot be selected this way and the caller
            must fall back to a documented default.
    """
    image_ids = val_index["image_id"].astype(str).tolist()
    truth = leaf_map_pairs(val_index)
    covered = set(val_index.loc[val_index["leaf_id"].notna(), "image_id"].astype(str))
    if not truth:
        raise ValueError(
            "no same-leaf pairs in the validation split; cannot select thresholds "
            "against the leaf map"
        )

    hamming_pairs = {
        t: set(candidate_pairs(image_ids, hashes, t))
        for t in hamming_grid
        if t <= MAX_EXACT_THRESHOLD
    }
    cosine_sets = {c: set(cosine_pairs(image_ids, normalised_vectors, c)) for c in cosine_grid}

    grid: list[dict[str, float | int]] = []
    best: tuple[tuple[float, float], int, float, PairScore] | None = None

    for t, h_pairs in hamming_pairs.items():
        for c, c_pairs in cosine_sets.items():
            score = score_pairs(h_pairs | c_pairs, truth, covered)
            grid.append({"hamming": t, "cosine": c, **score.as_dict()})
            # Ties on F1 break towards recall. Merging two images that are not
            # really duplicates only makes the split stricter; missing a real
            # duplicate pair lets it straddle train and test, which is the
            # failure this whole stage exists to prevent.
            key = (score.f1, score.recall)
            if best is None or key > best[0]:
                best = (key, t, c, score)

    assert best is not None  # grid is non-empty: both grids have entries
    _, hamming, cosine, score = best
    return ThresholdChoice(hamming=hamming, cosine=cosine, validation_score=score, grid=grid)


def duplicate_pairs(
    image_ids: Sequence[str],
    hashes: np.ndarray,
    normalised_vectors: np.ndarray,
    hamming: int,
    cosine: float,
) -> tuple[list[Pair], dict[str, int]]:
    """Union of the two detectors, plus a breakdown of what each contributed."""
    from_hash = set(candidate_pairs(image_ids, hashes, hamming))
    from_embedding = set(cosine_pairs(image_ids, normalised_vectors, cosine))
    union = from_hash | from_embedding
    breakdown = {
        "phash_only": len(from_hash - from_embedding),
        "embedding_only": len(from_embedding - from_hash),
        "both": len(from_hash & from_embedding),
        "union": len(union),
    }
    return sorted(union), breakdown


def agreement_with_leaf_map(groups: pd.Series, index: pd.DataFrame) -> dict[str, float | int]:
    """Compare our partition to the leaf map's, on the images the map covers.

    Reports pair precision/recall and the adjusted Rand index. ARI is included
    because pair-F1 alone can look healthy while the partition is badly
    fragmented.
    """
    covered = index[index["leaf_id"].notna()].copy()
    if covered.empty:
        return {"covered_images": 0}

    covered["group_id"] = covered["image_id"].astype(str).map(groups)
    truth = leaf_map_pairs(covered)
    covered_ids = set(covered["image_id"].astype(str))

    predicted: set[Pair] = set()
    for _, rows in covered.groupby("group_id"):
        ids = sorted(rows["image_id"].astype(str))
        if len(ids) > 1:
            predicted.update(combinations(ids, 2))

    score = score_pairs(predicted, truth, covered_ids)
    return {
        "covered_images": len(covered),
        "adjusted_rand_index": float(
            adjusted_rand_score(covered["leaf_id"].astype(str), covered["group_id"].astype(str))
        ),
        **score.as_dict(),
    }
