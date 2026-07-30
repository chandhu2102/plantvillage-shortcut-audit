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

from src.dedup.capture import DEFAULT_MAX_RUN, segment_capture_runs
from src.dedup.hashing import candidate_pairs
from src.dedup.pairs import TooManyPairsError, encode, to_string_pairs, union
from src.dedup.similarity import cosine_pairs

#: Candidate cuts for the capture-run segmentation. Consecutive frames of one
#: leaf sit well above these; consecutive frames of *different* leaves in the
#: same session sit around them, which is what makes the cut informative.
DEFAULT_SIMILARITY_GRID: tuple[float, ...] = (0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.93)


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
    """The selected segmentation cut and the grid that justified it."""

    #: Cosine below which two consecutive frames are taken to be different
    #: leaves. The only fitted parameter in the grouping.
    similarity_cut: float
    #: Adjusted Rand index against the leaf map on the validation slice.
    validation_ari: float
    validation_score: PairScore
    grid: list[dict[str, float | int | str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "similarity_cut": self.similarity_cut,
            "validation_ari": self.validation_ari,
            "validation": self.validation_score.as_dict(),
            "grid": self.grid,
        }


def select_thresholds(
    val_index: pd.DataFrame,
    hashes: np.ndarray,
    normalised_vectors: np.ndarray,
    similarity_grid: Sequence[float] = DEFAULT_SIMILARITY_GRID,
    max_run: int = DEFAULT_MAX_RUN,
) -> ThresholdChoice:
    """Fit the capture-run similarity cut on the validation slice.

    The objective is the adjusted Rand index of the resulting *partition*
    against the published leaf map, not pairwise F1. Pairwise F1 can look
    healthy while the partition is badly fragmented, and it is the partition
    that decides the splits.

    Runs on validation only. The whole grid is returned alongside the winner so
    the sensitivity of the choice is visible in ``results/`` rather than hidden
    behind one number.

    Raises:
        ValueError: if the validation slice has no leaf-map coverage, in which
            case the caller must fall back to a transferred cut.
    """
    del hashes  # exact-hash edges use a fixed threshold of 0; nothing to fit
    index = val_index.reset_index(drop=True)
    truth, covered = leaf_map_pair_codes(index)
    if not len(truth):
        raise ValueError(
            "no same-leaf pairs in the validation split; cannot select thresholds "
            "against the leaf map"
        )

    n = len(index)
    leaf_ids = index["leaf_id"].astype(str)
    grid: list[dict[str, float | int | str]] = []
    best: tuple[float, float, PairScore] | None = None

    for cut in similarity_grid:
        runs = segment_capture_runs(index, normalised_vectors, cut, max_run=max_run)
        predicted = _partition_pair_codes(runs.to_numpy(), n)
        score = score_pair_codes(predicted, truth, covered, n)
        ari = float(adjusted_rand_score(leaf_ids[covered], runs.to_numpy()[covered]))
        grid.append({"similarity_cut": cut, "ari": ari, "status": "ok", **score.as_dict()})
        if best is None or ari > best[0]:
            best = (ari, cut, score)

    assert best is not None  # the grid is never empty
    ari, cut, score = best
    return ThresholdChoice(
        similarity_cut=cut, validation_ari=ari, validation_score=score, grid=grid
    )


def _partition_pair_codes(group_ids: np.ndarray, n: int) -> np.ndarray:
    """Every within-group pair of a partition, as encoded codes."""
    blocks: list[np.ndarray] = []
    frame = pd.DataFrame({"group": group_ids, "position": np.arange(n)})
    for _, rows in frame.groupby("group"):
        members = rows["position"].to_numpy()
        if len(members) < 2:
            continue
        left, right = np.triu_indices(len(members), k=1)
        blocks.append(encode(members[left], members[right], n))
    return np.unique(np.concatenate(blocks)) if blocks else np.array([], dtype=np.int64)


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
    """Pairwise detector union. Reporting only — the grouping uses capture runs.

    Kept so the dedup audit can report what a purely pairwise detector would
    have found, which is the comparison that shows why the grouping does not
    use one.
    """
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
    "DEFAULT_SIMILARITY_GRID",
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
