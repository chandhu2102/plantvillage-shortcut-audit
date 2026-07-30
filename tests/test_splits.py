"""Grouping and splitting.

The central claim of this project is that grouped splits change the headline
number. That claim is only worth anything if the grouping is actually correct
and the splits actually respect it, so these tests exercise the union-find, the
greedy grouped split, and the leakage assertion on synthetic data where the
right answer is known.

``test_leakage.py`` re-checks the same guarantee against the artifacts a real
run writes to disk; this file checks the logic that produces them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.splits import (
    DEFAULT_FRACTIONS,
    SPLITS,
    LeakageError,
    UnionFind,
    assert_no_group_spans_splits,
    build_groups,
    count_groups_crossing,
    group_stats,
    grouped_stratified_split,
    random_stratified_split,
    split_summary,
)

# ------------------------------------------------------------------ union-find


def test_union_find_merges_transitively() -> None:
    uf = UnionFind(["a", "b", "c", "d"])
    uf.union("a", "b")
    uf.union("b", "c")
    assert uf.find("a") == uf.find("c")
    assert uf.find("d") != uf.find("a")


def test_union_find_is_order_independent() -> None:
    """A~B, C~B must give the same partition as B~A, B~C."""
    forward = UnionFind(["a", "b", "c"])
    forward.union("a", "b")
    forward.union("c", "b")
    backward = UnionFind(["a", "b", "c"])
    backward.union("b", "a")
    backward.union("b", "c")

    def partition(uf: UnionFind) -> set[frozenset[str]]:
        by_root: dict[str, set[str]] = {}
        for item, root in uf.groups().items():
            by_root.setdefault(root, set()).add(item)
        return {frozenset(v) for v in by_root.values()}

    assert partition(forward) == partition(backward)


# -------------------------------------------------------------------- grouping


def test_build_groups_covers_every_image_and_keeps_singletons() -> None:
    ids = [f"img{i}" for i in range(6)]
    groups = build_groups(ids, [("img0", "img1"), ("img1", "img2")])

    assert list(groups.index) == ids
    assert groups.notna().all()
    assert groups["img0"] == groups["img1"] == groups["img2"]
    assert len({groups[i] for i in ("img3", "img4", "img5")}) == 3  # untouched singletons


def test_build_groups_chains_a_transitive_run() -> None:
    """A~B~C~D collapses to one group even though A and D were never paired."""
    ids = [f"img{i}" for i in range(4)]
    groups = build_groups(ids, [("img0", "img1"), ("img1", "img2"), ("img2", "img3")])
    assert groups.nunique() == 1


def test_build_groups_rejects_a_pair_outside_the_index() -> None:
    with pytest.raises(KeyError, match="outside the index"):
        build_groups(["a", "b"], [("a", "ghost")])


def test_group_stats_counts_cross_label_groups() -> None:
    """A duplicate group whose members disagree on the label is worth surfacing."""
    ids = ["a", "b", "c", "d"]
    groups = build_groups(ids, [("a", "b"), ("c", "d")])
    labels = pd.Series({"a": "rust", "b": "scab", "c": "rust", "d": "rust"})

    stats = group_stats(groups, labels)
    assert stats.n_images == 4
    assert stats.n_groups == 2
    assert stats.n_multi_groups == 2
    assert stats.images_in_multi_groups == 4
    assert stats.n_singletons == 0
    assert stats.cross_label_groups == 1


# ------------------------------------------------------- random (naive) split


def test_random_split_covers_everything_exactly_once() -> None:
    labels = pd.Series({f"i{k}": f"c{k % 4}" for k in range(200)})
    assignment = random_stratified_split(labels, seed=0)
    assert assignment.notna().all()
    assert set(assignment.unique()) <= set(SPLITS)
    assert len(assignment) == len(labels)


def test_random_split_is_stratified_and_seed_reproducible() -> None:
    labels = pd.Series({f"i{k}": f"c{k % 4}" for k in range(400)})
    a = random_stratified_split(labels, seed=7)
    b = random_stratified_split(labels, seed=7)
    assert a.equals(b)
    assert not a.equals(random_stratified_split(labels, seed=8))

    per_class = split_summary(a, labels)
    for label in per_class.index:
        share = per_class.loc[label, "train"] / per_class.loc[label].sum()
        assert abs(share - DEFAULT_FRACTIONS["train"]) < 0.05


# ------------------------------------------------------------- grouped split


def _synthetic(
    n_classes: int = 5, per_class: int = 60, group_size: int = 4
) -> tuple[pd.Series, pd.Series]:
    """Images in duplicate groups of ``group_size``, all members sharing a label."""
    labels: dict[str, str] = {}
    pairs: list[tuple[str, str]] = []
    for c in range(n_classes):
        for start in range(0, per_class, group_size):
            members = [f"c{c}_i{start + k}" for k in range(group_size)]
            for m in members:
                labels[m] = f"class{c}"
            pairs += [(members[0], m) for m in members[1:]]
    label_series = pd.Series(labels)
    groups = build_groups(list(label_series.index), pairs)
    return label_series, groups


def test_grouped_split_never_splits_a_group() -> None:
    labels, groups = _synthetic()
    assignment = grouped_stratified_split(labels, groups, seed=0)
    assert_no_group_spans_splits(assignment, groups)  # must not raise


def test_grouped_split_assigns_every_image() -> None:
    labels, groups = _synthetic()
    assignment = grouped_stratified_split(labels, groups, seed=0)
    assert assignment.notna().all()
    assert list(assignment.index) == list(labels.index)


def test_grouped_split_stays_near_the_target_proportions() -> None:
    """Groups are atomic, so exact stratification is impossible; near is enough."""
    labels, groups = _synthetic(n_classes=6, per_class=120, group_size=4)
    assignment = grouped_stratified_split(labels, groups, seed=1)
    for split, target in DEFAULT_FRACTIONS.items():
        share = (assignment == split).mean()
        assert abs(share - target) < 0.06, f"{split}: {share:.3f} vs {target}"


def test_grouped_split_keeps_every_class_in_every_split() -> None:
    labels, groups = _synthetic(n_classes=5, per_class=40, group_size=4)
    assignment = grouped_stratified_split(labels, groups, seed=3)
    table = split_summary(assignment, labels)
    assert (table > 0).all().all(), f"empty stratum:\n{table}"


def test_grouped_split_is_seed_reproducible() -> None:
    labels, groups = _synthetic()
    a = grouped_stratified_split(labels, groups, seed=11)
    b = grouped_stratified_split(labels, groups, seed=11)
    assert a.equals(b)


def test_grouped_split_handles_a_class_trapped_in_one_group() -> None:
    """All of a class in one duplicate group: it cannot reach three splits.

    The right behaviour is to place it whole and carry on, not to crash or to
    silently break the group.
    """
    labels = pd.Series(
        {f"a{i}": "trapped" for i in range(10)} | {f"b{i}": "normal" for i in range(60)}
    )
    pairs = [("a0", f"a{i}") for i in range(1, 10)]
    groups = build_groups(list(labels.index), pairs)

    assignment = grouped_stratified_split(labels, groups, seed=0)
    assert_no_group_spans_splits(assignment, groups)
    assert assignment[[f"a{i}" for i in range(10)]].nunique() == 1


def test_grouped_split_rejects_mismatched_indexes() -> None:
    labels = pd.Series({"a": "x", "b": "y"})
    groups = pd.Series({"a": "g0"})
    with pytest.raises(ValueError, match="share an index"):
        grouped_stratified_split(labels, groups, seed=0)


# ------------------------------------------------------------------- leakage


def test_assertion_fires_when_a_group_spans_splits() -> None:
    groups = pd.Series({"a": "g0", "b": "g0", "c": "g1"})
    assignment = pd.Series({"a": "train", "b": "test", "c": "train"})
    with pytest.raises(LeakageError, match="span multiple splits"):
        assert_no_group_spans_splits(assignment, groups)


def test_assertion_passes_on_a_clean_split() -> None:
    groups = pd.Series({"a": "g0", "b": "g0", "c": "g1"})
    assignment = pd.Series({"a": "train", "b": "train", "c": "test"})
    assert_no_group_spans_splits(assignment, groups)


def test_count_groups_crossing_measures_rather_than_asserts() -> None:
    """Experiment 1 needs the leakage *quantified*, not rejected."""
    groups = pd.Series({"a": "g0", "b": "g0", "c": "g1", "d": "g1", "e": "g2"})
    assignment = pd.Series({"a": "train", "b": "test", "c": "train", "d": "train", "e": "test"})

    counts = count_groups_crossing(assignment, groups)
    assert counts["groups_crossing"] == 1
    assert counts["images_in_crossing_groups"] == 2
    assert counts["test_images_with_a_train_twin"] == 1


def test_random_split_leaks_and_grouped_split_does_not() -> None:
    """The experiment-2 claim in miniature, on data where duplicates are known."""
    labels, groups = _synthetic(n_classes=4, per_class=80, group_size=4)

    naive = random_stratified_split(labels, seed=0)
    assert count_groups_crossing(naive, groups)["groups_crossing"] > 0

    grouped = grouped_stratified_split(labels, groups, seed=0)
    assert count_groups_crossing(grouped, groups)["groups_crossing"] == 0


def test_fraction_validation() -> None:
    labels = pd.Series({"a": "x"})
    with pytest.raises(ValueError, match="must sum to 1"):
        random_stratified_split(labels, seed=0, fractions={"train": 0.5, "val": 0.2, "test": 0.2})
    with pytest.raises(ValueError, match="must cover exactly"):
        random_stratified_split(labels, seed=0, fractions={"train": 0.5, "test": 0.5})


def test_partition_covers_all_items_without_overlap() -> None:
    """Rounding must not drop or duplicate an image at the split boundaries."""
    labels = pd.Series({f"i{k}": "only" for k in range(np.random.default_rng(0).integers(7, 97))})
    assignment = random_stratified_split(labels, seed=0)
    assert assignment.notna().all()
    assert len(assignment) == len(labels)
