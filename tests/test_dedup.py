"""Near-duplicate detection.

The banded-LSH candidate step is an optimisation, and an optimisation that
silently drops true pairs would understate the leakage this project exists to
measure. So the main test here checks it against brute force on random hashes.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from src.dedup.audit import (
    agreement_with_leaf_map,
    duplicate_pairs,
    leaf_map_pair_codes,
    leaf_map_pairs,
    normalise_pair,
    score_pair_codes,
    select_thresholds,
)
from src.dedup.hashing import HASH_BYTES, MAX_EXACT_THRESHOLD, candidate_pairs, hamming
from src.dedup.pairs import MAX_PAIRS, TooManyPairsError, encode, to_string_pairs
from src.dedup.similarity import cosine_pairs, similarity_quantiles


def _as_string_pairs(codes: np.ndarray, ids: list[str]) -> set[tuple[str, str]]:
    """Decode pair codes and normalise, so tests read in terms of image ids."""
    return {normalise_pair(a, b) for a, b in to_string_pairs(codes, ids)}

# --------------------------------------------------------------------- hashing


def _hashes(*rows: list[int]) -> np.ndarray:
    """Build (n, HASH_BYTES) uint8 hashes, zero-padding each row."""
    array = np.zeros((len(rows), HASH_BYTES), dtype=np.uint8)
    for i, row in enumerate(rows):
        array[i, : len(row)] = row
    return array


def _random_hashes(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 256, size=(n, HASH_BYTES), dtype=np.uint8)


def test_hamming_counts_differing_bits() -> None:
    a = _hashes([0b1011, 0b0000_0000], [0b0000_0000])
    b = _hashes([0b1000, 0b0000_0111], [0b0000_0111])
    assert hamming(a, b).tolist() == [2 + 3, 3]


def _brute_force(ids: list[str], hashes: np.ndarray, threshold: int) -> set[tuple[str, str]]:
    return {
        normalise_pair(ids[i], ids[j])
        for i, j in combinations(range(len(ids)), 2)
        if int(hamming(hashes[i : i + 1], hashes[j : j + 1])[0]) <= threshold
    }


@pytest.mark.parametrize("threshold", [0, 2, 8, 16, MAX_EXACT_THRESHOLD])
def test_banded_lsh_finds_exactly_the_brute_force_pairs(threshold: int) -> None:
    """Banding must be exhaustive, not merely fast.

    With ``threshold + 1`` bands, at most ``threshold`` of them can contain a
    differing bit, so at least one band matches exactly and no true pair can
    escape bucketing. If this ever regresses the project would silently
    understate the leakage it exists to measure.
    """
    rng = np.random.default_rng(0)
    base = _random_hashes(40, rng)
    # Perturbed copies, so near-duplicates at a range of distances exist.
    perturbed = base[:20].copy()
    for row in range(len(perturbed)):
        flips = rng.choice(HASH_BYTES, size=2, replace=False)
        perturbed[row, flips] ^= rng.integers(1, 16, size=2, dtype=np.uint8)
    hashes = np.concatenate([base, perturbed])
    ids = [f"img{i:03d}" for i in range(len(hashes))]

    found = _as_string_pairs(candidate_pairs(len(ids), hashes, threshold), ids)
    assert found == _brute_force(ids, hashes, threshold)


def test_identical_hashes_pair_at_threshold_zero() -> None:
    ids = ["a", "b", "c"]
    hashes = _hashes([7], [7], [99])
    assert _as_string_pairs(candidate_pairs(3, hashes, 0), ids) == {("a", "b")}


def test_pair_codes_are_unique_and_sorted() -> None:
    codes = candidate_pairs(3, _hashes([1], [1], [1]), 0)
    assert len(codes) == 3
    assert list(codes) == sorted(set(codes.tolist()))


def test_threshold_above_banding_guarantee_is_rejected() -> None:
    """Silently missing pairs above the guarantee would understate leakage."""
    with pytest.raises(ValueError, match="band decomposition"):
        candidate_pairs(1, _hashes([1]), MAX_EXACT_THRESHOLD + 1)


def test_hash_and_id_length_must_match() -> None:
    with pytest.raises(ValueError, match="ids but"):
        candidate_pairs(2, _hashes([1]), 0)


def test_wrong_hash_shape_is_rejected() -> None:
    with pytest.raises(ValueError, match="expected"):
        candidate_pairs(3, np.zeros((3, 8), dtype=np.uint8), 0)


# ------------------------------------------------------------------- encoding


def test_pair_encoding_round_trips() -> None:
    n = 54_306
    a = np.array([0, 17, 54_304], dtype=np.int64)
    b = np.array([1, 3, 54_305], dtype=np.int64)
    codes = encode(a, b, n)
    assert codes.dtype == np.int64
    left, right = codes // n, codes % n
    # encode normalises so the smaller index comes first
    assert left.tolist() == [0, 3, 54_304]
    assert right.tolist() == [1, 17, 54_305]


# ------------------------------------------------------------------ similarity


def _unit(rows: list[list[float]]) -> np.ndarray:
    array = np.asarray(rows, dtype=np.float32)
    return array / np.linalg.norm(array, axis=1, keepdims=True)


def test_cosine_pairs_matches_a_direct_computation() -> None:
    rng = np.random.default_rng(1)
    vectors = _unit(rng.normal(size=(60, 16)).tolist())
    ids = [f"v{i:02d}" for i in range(len(vectors))]
    threshold = 0.3

    expected = {
        normalise_pair(ids[i], ids[j])
        for i, j in combinations(range(len(ids)), 2)
        if float(vectors[i] @ vectors[j]) >= threshold
    }
    assert _as_string_pairs(cosine_pairs(len(ids), vectors, threshold), ids) == expected


def test_cosine_pairs_is_chunk_size_invariant() -> None:
    rng = np.random.default_rng(2)
    vectors = _unit(rng.normal(size=(50, 8)).tolist())
    chunked = cosine_pairs(50, vectors, 0.2, chunk_rows=7)
    whole = cosine_pairs(50, vectors, 0.2)
    assert chunked.tolist() == whole.tolist()


def test_cosine_pairs_excludes_self_matches() -> None:
    vectors = _unit([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert _as_string_pairs(cosine_pairs(3, vectors, 0.99), ["a", "b", "c"]) == {("a", "b")}


def test_an_explosive_threshold_is_rejected_rather_than_materialised() -> None:
    """A cut that matches everything is not a duplicate detector.

    Left unguarded it would allocate tens of gigabytes of pairs before anything
    noticed; the guard turns it into a grid point recorded as rejected.
    """
    n = 12_000
    identical = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (n, 1))
    assert n * (n - 1) // 2 > MAX_PAIRS // 10  # the test is actually exercising the guard
    with pytest.raises(TooManyPairsError, match="too loose"):
        cosine_pairs(n, identical, -1.0)


def test_similarity_quantiles_are_monotone() -> None:
    rng = np.random.default_rng(3)
    vectors = _unit(rng.normal(size=(200, 32)).tolist())
    quantiles = similarity_quantiles(vectors, sample=100)
    values = [quantiles[q] for q in sorted(quantiles)]
    assert values == sorted(values)


# ----------------------------------------------------------- scoring vs leaf map


def _index_with_leaves() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d", "e"],
            "leaf_id": ["leaf1", "leaf1", "leaf2", "leaf2", None],
            "label": ["x", "x", "x", "x", "x"],
        }
    )


def test_leaf_map_pairs_ignores_uncovered_images() -> None:
    pairs = leaf_map_pairs(_index_with_leaves())
    assert pairs == {("a", "b"), ("c", "d")}


def _codes(index: pd.DataFrame, wanted: list[tuple[str, str]]) -> np.ndarray:
    """Encode named pairs against the positions in ``index``."""
    position = {image_id: i for i, image_id in enumerate(index["image_id"])}
    n = len(index)
    left = np.array([position[a] for a, _ in wanted], dtype=np.int64)
    right = np.array([position[b] for _, b in wanted], dtype=np.int64)
    return np.sort(encode(left, right, n))


def test_score_excludes_uncoverable_predictions() -> None:
    """A predicted pair touching an unmapped image is unknown, not wrong.

    Counting it as a false positive would punish the detector for the leaf
    map's 74% coverage rather than for its own behaviour.
    """
    index = _index_with_leaves()
    truth, covered = leaf_map_pair_codes(index)

    score = score_pair_codes(
        _codes(index, [("a", "b"), ("a", "e")]), truth, covered, len(index)
    )
    assert score.n_predicted == 2
    assert score.n_scorable == 1
    assert score.precision == 1.0
    assert score.recall == 0.5


def test_score_penalises_a_genuine_false_positive() -> None:
    index = _index_with_leaves()
    truth, covered = leaf_map_pair_codes(index)

    score = score_pair_codes(
        _codes(index, [("a", "b"), ("a", "c")]), truth, covered, len(index)
    )
    assert score.n_scorable == 2
    assert score.precision == 0.5


def test_score_handles_no_predictions() -> None:
    index = _index_with_leaves()
    truth, covered = leaf_map_pair_codes(index)
    score = score_pair_codes(np.array([], dtype=np.int64), truth, covered, len(index))
    assert score.precision == 0.0
    assert score.recall == 0.0
    assert score.f1 == 0.0


# ------------------------------------------------------------ threshold choice


def test_threshold_selection_picks_the_cut_that_matches_the_leaf_map() -> None:
    """Two leaves, four consecutive frames: a cut that separates them should win.

    Frames 10 and 11 are one leaf, 12 and 13 another. A loose cut runs all four
    together; a tight one splits them at the visual boundary.
    """
    index = pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d"],
            "join_key": [f"uuid___Scab {n}" for n in (10, 11, 12, 13)],
            "label": ["Apple___Apple_scab"] * 4,
            "leaf_id": ["leaf1", "leaf1", "leaf2", "leaf2"],
        }
    )
    # a~b and c~d are near-identical; b to c drops to cosine 0.3, which a cut
    # of 0.1 tolerates (merging both leaves into one run) and 0.5 does not.
    vectors = _unit([[1, 0.02], [1.0, 0.0], [0.3, 0.954], [0.32, 0.947]])

    choice = select_thresholds(
        index, _hashes([1], [2], [3], [4]), vectors, similarity_grid=(0.1, 0.5)
    )
    assert choice.similarity_cut == 0.5
    assert choice.validation_ari == 1.0


def test_threshold_grid_is_reported_in_full() -> None:
    """The sensitivity of the choice has to be visible, not just the winner."""
    index = pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d"],
            "join_key": [f"uuid___Scab {n}" for n in (10, 11, 12, 13)],
            "label": ["Apple___Apple_scab"] * 4,
            "leaf_id": ["leaf1", "leaf1", "leaf2", "leaf2"],
        }
    )
    vectors = _unit([[1, 0.02], [1.0, 0.0], [0.3, 0.954], [0.32, 0.947]])
    grid = (0.1, 0.5, 0.9)

    choice = select_thresholds(index, _hashes([1], [2], [3], [4]), vectors, similarity_grid=grid)
    assert [g["similarity_cut"] for g in choice.grid] == list(grid)
    assert all("ari" in g for g in choice.grid)


def test_threshold_selection_requires_leaf_map_coverage() -> None:
    index = pd.DataFrame({"image_id": ["a", "b"], "leaf_id": [None, None], "label": ["x", "x"]})
    index = index.assign(join_key=["uuid___Scab 1", "uuid___Scab 2"])
    with pytest.raises(ValueError, match="cannot select thresholds"):
        select_thresholds(index, _hashes([1], [2]), _unit([[1, 0], [0, 1]]))


def test_duplicate_pairs_reports_what_each_detector_contributed() -> None:
    ids = ["a", "b", "c"]
    hashes = _hashes([0], [0], [0xFF] * HASH_BYTES)  # a~b by hash
    vectors = _unit([[1, 0], [0, 1], [0, 1]])  # b~c by embedding

    pairs, breakdown = duplicate_pairs(ids, hashes, vectors, hamming=0, cosine=0.99)
    assert set(pairs) == {("a", "b"), ("b", "c")}
    assert breakdown == {"phash_only": 1, "embedding_only": 1, "both": 0, "union": 2}


def test_agreement_reports_ari_and_pair_scores() -> None:
    index = _index_with_leaves()
    groups = pd.Series({"a": "g0", "b": "g0", "c": "g1", "d": "g1", "e": "g2"})

    agreement = agreement_with_leaf_map(groups, index)
    assert agreement["covered_images"] == 4
    assert agreement["adjusted_rand_index"] == 1.0
    assert agreement["precision"] == 1.0
    assert agreement["recall"] == 1.0
