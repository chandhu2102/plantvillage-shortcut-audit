"""Near-duplicate audit: choose thresholds, build groups, report agreement.

The thresholds are chosen on the validation split only, scored against
``leaf-map.json`` — the leaf-identity map published alongside PlantVillage.
Using it this way is deliberate and limited:

* it is *pseudo*-ground-truth. It covers about three quarters of the files and
  misses several classes entirely, and its provenance is not documented;
* so it selects thresholds and cross-checks the result, and never defines the
  splits themselves. If our clustering and the map disagree, that disagreement
  is reported rather than resolved by tuning.

Everything here works on pairs encoded as ``int64`` (see ``src.dedup.pairs``).
Two images are a duplicate pair if either detector fires; groups are the
transitive closure of those pairs (``src.data.splits``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.dedup.hashing import MAX_EXACT_THRESHOLD, candidate_pairs
from src.dedup.pairs import TooManyPairsError, encode, to_string_pairs, union
from src.dedup.similarity import cosine_pairs

#: Distances over 256 bits, so these are far tighter than the same numbers
#: would be on a 64-bit hash. 16/256 is about 6% of bits differing.
DEFAULT_HAMMING_GRID: tuple[int, ...] = (0, 4, 8, 12, 16)
DEFAULT_COSINE_GRID: tuple[float, ...] = (0.90, 0.93, 0.95, 0.97, 0.98, 0.99)


def leaf_map_pair_codes(index: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Same-leaf pairs implied by ``leaf_id``, plus a mask of covered rows.

    Rows without a resolved ``leaf_id`` contribute nothing — they are unknown,
    not known-negative, which is why scoring below is restricted to the covered
    subset.

    Returns:
        ``(pair codes, covered mask)``, both positional over ``index`` rows.
    """
    n = len(index)
    covered = index["leaf_id"].notna().to_numpy()
    positions = np.arange(n)

    blocks: list[np.ndarray] = []
    frame = pd.DataFrame({"leaf_id": index["leaf_id"].to_numpy(), "position": positions})
    for _, rows in frame[covered].groupby("leaf_id"):
        members = rows["position"].to_numpy()
        if len(members) < 2:
            continue
        left, right = np.triu_indices(len(members), k=1)
        blocks.append(encode(members[left], members[right], n))

    if not blocks:
        return np.array([], dtype=np.int64), covered
    return np.unique(np.concatenate(blocks)), covered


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

    @classmethod
    def rejected(cls) -> PairScore:
        """The score for a threshold too loose to evaluate."""
        return cls(0.0, 0.0, 0.0, 0, 0, 0)


def score_pair_codes(
    predicted: np.ndarray, truth: np.ndarray, covered: np.ndarray, n: int
) -> PairScore:
    """Precision/recall of ``predicted`` against ``truth``.

    Only pairs whose *both* endpoints carry a leaf id can be judged, so
    precision is computed over that subset. Predicted pairs touching an
    uncovered image are counted in ``n_predicted`` but excluded from scoring:
    calling them false positives would penalise the detector for the map's
    incompleteness rather than for its own behaviour.
    """
    predicted = np.asarray(predicted, dtype=np.int64)
    left, right = predicted // n, predicted % n
    scorable = predicted[covered[left] & covered[right]] if len(predicted) else predicted

    true_positives = int(np.isin(scorable, truth, assume_unique=True).sum())
    precision = true_positives / len(scorable) if len(scorable) else 0.0
    recall = true_positives / len(truth) if len(truth) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return PairScore(
        precision=precision,
        recall=recall,
        f1=f1,
        n_predicted=len(predicted),
        n_true=len(truth),
        n_scorable=len(scorable),
    )


@dataclass(frozen=True, slots=True)
class ThresholdChoice:
    """The selected thresholds and the grid that justified them."""

    hamming: int
    cosine: float
    validation_score: PairScore
    grid: list[dict[str, float | int | str]] = field(default_factory=list)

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

    Runs on the validation split only. The whole grid is returned alongside the
    winner so the sensitivity of the choice is visible in ``results/`` rather
    than hidden behind a single number, and grid points rejected for producing
    an implausible number of pairs are recorded as rejected rather than dropped.

    Raises:
        ValueError: if the validation split has no leaf-map coverage at all, or
            if no grid point was evaluable.
    """
    n = len(val_index)
    truth, covered = leaf_map_pair_codes(val_index)
    if not len(truth):
        raise ValueError(
            "no same-leaf pairs in the validation split; cannot select thresholds "
            "against the leaf map"
        )

    hamming_sets: dict[int, np.ndarray | None] = {
        t: _try(lambda t=t: candidate_pairs(n, hashes, t))  # type: ignore[misc]
        for t in hamming_grid
        if t <= MAX_EXACT_THRESHOLD
    }
    cosine_sets: dict[float, np.ndarray | None] = {
        c: _try(lambda c=c: cosine_pairs(n, normalised_vectors, c))  # type: ignore[misc]
        for c in cosine_grid
    }

    grid: list[dict[str, float | int | str]] = []
    best: tuple[tuple[float, float], int, float, PairScore] | None = None

    for t, h_pairs in hamming_sets.items():
        for c, c_pairs in cosine_sets.items():
            if h_pairs is None or c_pairs is None:
                grid.append({"hamming": t, "cosine": c, "status": "rejected_too_many_pairs"})
                continue
            score = score_pair_codes(union(h_pairs, c_pairs), truth, covered, n)
            grid.append({"hamming": t, "cosine": c, "status": "ok", **score.as_dict()})
            # Ties on F1 break towards recall. Merging two images that are not
            # really duplicates only makes the split stricter; missing a real
            # duplicate pair lets it straddle train and test, which is the
            # failure this stage exists to prevent.
            key = (score.f1, score.recall)
            if best is None or key > best[0]:
                best = (key, t, c, score)

    if best is None:
        raise ValueError("every grid point was rejected; widen the thresholds")

    _, hamming, cosine, score = best
    return ThresholdChoice(hamming=hamming, cosine=cosine, validation_score=score, grid=grid)


def _try(build: Callable[[], np.ndarray]) -> np.ndarray | None:
    """Run one grid point, mapping an explosive threshold to ``None``.

    A threshold that matches a large fraction of all image pairs is not a
    duplicate detector, and materialising its output would exhaust memory. It is
    recorded as rejected in the grid so the reader can see it was tried.
    """
    try:
        return build()
    except TooManyPairsError:
        return None


def duplicate_pairs(
    image_ids: Sequence[str],
    hashes: np.ndarray,
    normalised_vectors: np.ndarray,
    hamming: int,
    cosine: float,
) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Union of the two detectors, plus a breakdown of what each contributed."""
    n = len(image_ids)
    from_hash = candidate_pairs(n, hashes, hamming)
    from_embedding = cosine_pairs(n, normalised_vectors, cosine)
    both = np.intersect1d(from_hash, from_embedding, assume_unique=True)
    merged = union(from_hash, from_embedding)

    breakdown = {
        "phash_only": len(from_hash) - len(both),
        "embedding_only": len(from_embedding) - len(both),
        "both": len(both),
        "union": len(merged),
    }
    return to_string_pairs(merged, image_ids), breakdown


def agreement_with_leaf_map(groups: pd.Series, index: pd.DataFrame) -> dict[str, float | int]:
    """Compare our partition to the leaf map's, on the images the map covers.

    Reports pair precision/recall and the adjusted Rand index. ARI is included
    because pair-F1 alone can look healthy while the partition is badly
    fragmented.
    """
    covered_rows = index[index["leaf_id"].notna()].reset_index(drop=True)
    if covered_rows.empty:
        return {"covered_images": 0}

    covered_rows = covered_rows.assign(
        group_id=covered_rows["image_id"].astype(str).map(groups).to_numpy()
    )
    n = len(covered_rows)
    truth, covered = leaf_map_pair_codes(covered_rows)

    blocks: list[np.ndarray] = []
    positions = np.arange(n)
    frame = pd.DataFrame({"group_id": covered_rows["group_id"].to_numpy(), "position": positions})
    for _, rows in frame.groupby("group_id"):
        members = rows["position"].to_numpy()
        if len(members) < 2:
            continue
        left, right = np.triu_indices(len(members), k=1)
        blocks.append(encode(members[left], members[right], n))
    predicted = np.unique(np.concatenate(blocks)) if blocks else np.array([], dtype=np.int64)

    score = score_pair_codes(predicted, truth, covered, n)
    return {
        "covered_images": n,
        "adjusted_rand_index": float(
            adjusted_rand_score(
                covered_rows["leaf_id"].astype(str), covered_rows["group_id"].astype(str)
            )
        ),
        **score.as_dict(),
    }


def leaf_map_pairs(index: pd.DataFrame) -> set[tuple[str, str]]:
    """Same-leaf pairs as image-id tuples. For tests and reporting, not the hot path."""
    codes, _ = leaf_map_pair_codes(index.reset_index(drop=True))
    return set(to_string_pairs(codes, index["image_id"].astype(str).tolist()))


def normalise_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


__all__ = [
    "DEFAULT_COSINE_GRID",
    "DEFAULT_HAMMING_GRID",
    "PairScore",
    "ThresholdChoice",
    "agreement_with_leaf_map",
    "duplicate_pairs",
    "leaf_map_pair_codes",
    "leaf_map_pairs",
    "normalise_pair",
    "score_pair_codes",
    "select_thresholds",
]
