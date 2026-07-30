"""Splitting, with and without duplicate grouping.

Two split functions and one assertion:

``random_stratified_split``
    The literature's protocol, reproduced faithfully so experiment 1 measures
    the number that is actually reported. Near-duplicates land wherever chance
    puts them, which is the point.
``grouped_stratified_split``
    Every near-duplicate group is assigned whole to one split. This is the
    protocol for everything after experiment 1.
``assert_no_group_spans_splits``
    Enforced at write time and re-checked independently in the test suite.

Grouping itself is a union-find over near-duplicate pairs; the pairs come from
``src.dedup``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

SPLITS: Final[tuple[str, ...]] = ("train", "val", "test")

#: Fractions used everywhere unless a config overrides them.
DEFAULT_FRACTIONS: Final[dict[str, float]] = {"train": 0.70, "val": 0.15, "test": 0.15}
#: PlantDoc is small and its test set carries the field-domain headline, so it
#: gets a larger test share.
PLANTDOC_FRACTIONS: Final[dict[str, float]] = {"train": 0.60, "val": 0.15, "test": 0.25}


class LeakageError(AssertionError):
    """A near-duplicate group was found spanning more than one split."""


# ------------------------------------------------------------------- grouping


class UnionFind:
    """Disjoint sets over image ids, with path compression and union by size."""

    def __init__(self, items: Iterable[str]) -> None:
        self._parent: dict[str, str] = {item: item for item in items}
        self._size: dict[str, int] = dict.fromkeys(self._parent, 1)

    def find(self, item: str) -> str:
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:  # path compression
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self._size[ra] < self._size[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._size[ra] += self._size[rb]

    def groups(self) -> dict[str, str]:
        """image id -> group id, where the group id is its representative root."""
        return {item: self.find(item) for item in self._parent}


def build_groups(image_ids: Sequence[str], pairs: Iterable[tuple[str, str]]) -> pd.Series:
    """Cluster images into near-duplicate groups by transitive closure.

    Transitivity is the right call here even though near-duplicate similarity is
    not literally transitive: for leakage control we need a conservative
    partition, and merging a chain A~B~C into one group can only make the split
    stricter, never leakier.

    Args:
        image_ids: every image under consideration; singletons become their own
            group so that the returned series covers the whole index.
        pairs: near-duplicate pairs from the dedup stage.

    Returns:
        Series indexed by image id, values are group ids.
    """
    uf = UnionFind(image_ids)
    known = set(image_ids)
    for a, b in pairs:
        if a not in known or b not in known:
            raise KeyError(f"pair references an image outside the index: {(a, b)}")
        uf.union(a, b)
    mapping = uf.groups()
    return pd.Series(mapping, name="group_id").reindex(list(image_ids))


@dataclass(frozen=True, slots=True)
class GroupStats:
    """Shape of the duplicate structure, reported in the experiment-2 table."""

    n_images: int
    n_groups: int
    n_singletons: int
    n_multi_groups: int
    images_in_multi_groups: int
    largest_group: int
    cross_label_groups: int

    def as_dict(self) -> dict[str, int]:
        return {
            "n_images": self.n_images,
            "n_groups": self.n_groups,
            "n_singletons": self.n_singletons,
            "n_multi_groups": self.n_multi_groups,
            "images_in_multi_groups": self.images_in_multi_groups,
            "largest_group": self.largest_group,
            "cross_label_groups": self.cross_label_groups,
        }


def group_stats(groups: pd.Series, labels: pd.Series) -> GroupStats:
    """Summarise a grouping.

    ``cross_label_groups`` counts groups whose members carry more than one class
    label. Those are worth reporting on their own: a near-duplicate pair with
    disagreeing labels is either a label error or a pair of genuinely distinct
    images the detector merged.
    """
    sizes = groups.value_counts()
    per_group_labels = labels.groupby(groups).nunique()
    return GroupStats(
        n_images=len(groups),
        n_groups=len(sizes),
        n_singletons=int((sizes == 1).sum()),
        n_multi_groups=int((sizes > 1).sum()),
        images_in_multi_groups=int(sizes[sizes > 1].sum()),
        largest_group=int(sizes.max()) if len(sizes) else 0,
        cross_label_groups=int((per_group_labels > 1).sum()),
    )


# -------------------------------------------------------------------- splitting


def random_stratified_split(
    labels: pd.Series,
    seed: int,
    fractions: Mapping[str, float] = DEFAULT_FRACTIONS,
) -> pd.Series:
    """Stratify by label, ignore duplicates. The naive protocol of experiment 1."""
    _check_fractions(fractions)
    rng = np.random.default_rng(seed)
    assignment = pd.Series(index=labels.index, dtype=object, name="split")

    for _, idx in labels.groupby(labels).groups.items():
        members = np.array(list(idx))
        rng.shuffle(members)
        for split, chunk in zip(SPLITS, _partition(len(members), fractions), strict=True):
            start, stop = chunk
            assignment.loc[members[start:stop]] = split
    return assignment


def grouped_stratified_split(
    labels: pd.Series,
    groups: pd.Series,
    seed: int,
    fractions: Mapping[str, float] = DEFAULT_FRACTIONS,
) -> pd.Series:
    """Assign whole duplicate groups to splits, keeping class balance as close as possible.

    Exact stratification is not achievable once groups are atomic — a group of 30
    images has to go somewhere — so this is a greedy fill: process groups largest
    first (ties broken by a seeded shuffle) and give each one to whichever split
    is currently furthest short of its quota for that group's labels.

    Args:
        labels: class label per image.
        groups: group id per image, from ``build_groups``.
        seed: controls tie-breaking only; the greedy order is otherwise fixed.
        fractions: target proportions per split.

    Returns:
        Series of split names indexed like ``labels``.

    Raises:
        LeakageError: if the result somehow splits a group (defensive; the
            algorithm assigns per group, so this should be unreachable).
    """
    _check_fractions(fractions)
    if not labels.index.equals(groups.index):
        raise ValueError("labels and groups must share an index")

    # Work in plain dicts rather than groupby objects: the greedy loop touches
    # every group once and pandas indexing per group would dominate the runtime
    # on 54k images / ~8k groups.
    label_of, members_of = _as_plain_dicts(labels, groups)
    label_totals = Counter(label_of.values())

    # Remaining quota per split per label, and the targets to normalise against.
    need: dict[str, dict[str, float]] = {
        split: {label: total * fractions[split] for label, total in label_totals.items()}
        for split in SPLITS
    }
    target: dict[str, dict[str, float]] = {s: dict(need[s]) for s in SPLITS}

    rng = np.random.default_rng(seed)
    group_ids = list(members_of)
    rng.shuffle(group_ids)  # seeded tie-break
    group_ids.sort(key=lambda g: len(members_of[g]), reverse=True)

    assigned: dict[str, str] = {}
    for group_id in group_ids:
        members = members_of[group_id]
        counts = Counter(label_of[image_id] for image_id in members)
        chosen = max(SPLITS, key=lambda s: _fit_score(need[s], target[s], counts))
        for image_id in members:
            assigned[image_id] = chosen
        for label, count in counts.items():
            need[chosen][label] -= count

    _rescue_empty_strata(assigned, label_of, members_of)

    assignment = pd.Series(assigned, name="split").reindex(labels.index)
    assert_no_group_spans_splits(assignment, groups)
    return assignment


def _as_plain_dicts(
    labels: pd.Series, groups: pd.Series
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """``(image id -> label, group id -> member image ids)``."""
    label_of = {str(k): str(v) for k, v in labels.items()}
    members_of: dict[str, list[str]] = defaultdict(list)
    for image_id, group_id in groups.items():
        members_of[str(group_id)].append(str(image_id))
    return label_of, dict(members_of)


def _fit_score(
    need: Mapping[str, float], target: Mapping[str, float], counts: Mapping[str, int]
) -> float:
    """How well a group fits a split: remaining quota as a fraction of target.

    Normalising by target keeps rare classes competitive with common ones, which
    matters because PlantVillage class sizes span roughly 150 to 5,500 images.
    """
    score = 0.0
    for label, count in counts.items():
        denominator = max(target.get(label, 0.0), 1.0)
        score += count * (need.get(label, 0.0) / denominator)
    return score


def _rescue_empty_strata(
    assigned: dict[str, str],
    label_of: Mapping[str, str],
    members_of: Mapping[str, list[str]],
) -> None:
    """Ensure every class appears in every split where arithmetic allows it.

    A class whose images all sit in one huge duplicate group genuinely cannot be
    spread across three splits; that is a fact about the data and gets reported
    rather than engineered away. But a class left absent from ``test`` purely by
    greedy ordering would contribute a spurious zero to macro-F1, so we move its
    smallest group across.

    Mutates ``assigned`` in place. Whole groups move, so the no-leakage
    guarantee is preserved.
    """
    groups_of_label: dict[str, list[str]] = defaultdict(list)
    for group_id, members in members_of.items():
        for label in {label_of[m] for m in members}:
            groups_of_label[label].append(group_id)

    for label, group_ids in groups_of_label.items():
        if len(group_ids) < len(SPLITS):
            continue  # too few distinct groups to reach every split

        def count_in(split: str, ids: list[str] = group_ids, lab: str = label) -> int:
            return sum(
                1
                for g in ids
                for m in members_of[g]
                if label_of[m] == lab and assigned[m] == split
            )

        for split in SPLITS:
            if count_in(split):
                continue
            donor = max(SPLITS, key=count_in)
            donor_groups = sorted(
                (g for g in group_ids if any(assigned[m] == donor for m in members_of[g])),
                key=lambda g: len(members_of[g]),
            )
            # Never empty the donor of this label entirely.
            for group_id in donor_groups:
                moved = sum(1 for m in members_of[group_id] if label_of[m] == label)
                if moved < count_in(donor):
                    for m in members_of[group_id]:
                        assigned[m] = split
                    break


def _partition(n: int, fractions: Mapping[str, float]) -> list[tuple[int, int]]:
    """Contiguous [start, stop) ranges covering ``n`` items in SPLITS order."""
    bounds: list[tuple[int, int]] = []
    start = 0
    cumulative = 0.0
    for i, split in enumerate(SPLITS):
        cumulative += fractions[split]
        stop = n if i == len(SPLITS) - 1 else round(n * cumulative)
        bounds.append((start, stop))
        start = stop
    return bounds


def _check_fractions(fractions: Mapping[str, float]) -> None:
    if set(fractions) != set(SPLITS):
        raise ValueError(f"fractions must cover exactly {SPLITS}, got {sorted(fractions)}")
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {sum(fractions.values())}")


# ------------------------------------------------------------------- assertion


def assert_no_group_spans_splits(assignment: pd.Series, groups: pd.Series) -> None:
    """Fail if any duplicate group appears in more than one split.

    This is the project's central methodological guarantee, so it is checked at
    every point a split is produced or loaded, not only in the tests.

    Raises:
        LeakageError: naming the offending groups.
    """
    frame = pd.DataFrame({"split": assignment, "group_id": groups}).dropna()
    spanning = frame.groupby("group_id")["split"].nunique()
    offenders = spanning[spanning > 1]
    if len(offenders):
        raise LeakageError(
            f"{len(offenders)} duplicate group(s) span multiple splits, "
            f"e.g. {list(offenders.index[:5])}"
        )


def count_groups_crossing(assignment: pd.Series, groups: pd.Series) -> dict[str, int]:
    """Measure leakage in a split rather than assert against it.

    Used on experiment 1's random split: this is the count that quantifies how
    much of the naive number came from images the model had already seen.
    """
    frame = pd.DataFrame({"split": assignment, "group_id": groups}).dropna()
    per_group = frame.groupby("group_id")["split"].nunique()
    crossing = per_group[per_group > 1]
    crossing_ids = set(crossing.index)
    members = frame[frame["group_id"].isin(crossing_ids)]

    train_ids = set(frame.loc[frame["split"] == "train", "group_id"])
    test_rows = frame[(frame["split"] == "test") & (frame["group_id"].isin(train_ids))]

    return {
        "groups_crossing": len(crossing),
        "images_in_crossing_groups": len(members),
        "test_images_with_a_train_twin": len(test_rows),
    }


def split_summary(assignment: pd.Series, labels: pd.Series) -> pd.DataFrame:
    """Per-class counts per split, for the split-provenance table in results/."""
    frame = pd.DataFrame({"split": assignment, "label": labels})
    table = frame.pivot_table(index="label", columns="split", aggfunc="size", fill_value=0)
    return table.reindex(columns=[s for s in SPLITS if s in table.columns])


def load_split_assignment(path: str) -> tuple[pd.Series, pd.Series]:
    """Read a written split artifact back as ``(assignment, groups)``."""
    frame = pd.read_csv(path, index_col="image_id")
    return frame["split"], frame["group_id"]
