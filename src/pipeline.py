"""Shared, cached artifacts every experiment builds on.

Indexes, perceptual hashes, embeddings, duplicate groups and splits are
expensive and are needed by several experiments, so they are computed once and
cached under ``results/cache/``. Caches are keyed by what went into them, so
changing a threshold or a backbone produces a new artifact instead of silently
reusing an incompatible one.

The order matters and is enforced by the call graph rather than by convention:
thresholds are selected on a *validation* split that itself comes from a
provisional grouping, and the final grouping is then applied to the whole index.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from src.data.index import build_plantdoc_index, build_plantvillage_index, leaf_map_coverage
from src.data.splits import (
    DEFAULT_FRACTIONS,
    PLANTDOC_FRACTIONS,
    build_groups,
    grouped_stratified_split,
    random_stratified_split,
)
from src.dedup.audit import PairScore, ThresholdChoice, duplicate_pairs, select_thresholds
from src.dedup.hashing import HASH_BYTES, phash_many
from src.features.embeddings import EmbeddingCache, embed_index

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DATA_DIR: Final[Path] = REPO_ROOT / "data"
CACHE_DIR: Final[Path] = REPO_ROOT / "results" / "cache"

PLANTVILLAGE_ROOT: Final[Path] = DATA_DIR / "plantvillage"
PLANTDOC_ROOT: Final[Path] = DATA_DIR / "plantdoc"
LEAF_MAP_PATH: Final[Path] = PLANTVILLAGE_ROOT / "leaf-map.json"
CONDITION_CACHE: Final[Path] = DATA_DIR / "conditions"


@dataclass(frozen=True, slots=True)
class Dataset:
    """One dataset's index plus everything derived from it."""

    name: str
    index: pd.DataFrame
    hashes: np.ndarray
    embeddings: EmbeddingCache

    @property
    def image_ids(self) -> list[str]:
        return self.index["image_id"].astype(str).tolist()

    @property
    def labels(self) -> pd.Series:
        return pd.Series(
            self.index["label"].astype(str).to_numpy(),
            index=self.index["image_id"].astype(str),
            name="label",
        )


def load_index(name: str) -> pd.DataFrame:
    """Build (or reuse) the image index for ``plantvillage`` or ``plantdoc``."""
    cache = CACHE_DIR / f"index_{name}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    if name == "plantvillage":
        frame = build_plantvillage_index(PLANTVILLAGE_ROOT, LEAF_MAP_PATH)
    elif name == "plantdoc":
        frame = build_plantdoc_index(PLANTDOC_ROOT)
    else:
        raise ValueError(f"unknown dataset {name!r}")

    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache, index=False)
    return frame


def load_hashes(name: str, index: pd.DataFrame) -> np.ndarray:
    """Perceptual hashes for every row, cached alongside the index."""
    cache = CACHE_DIR / f"phash_{name}.npy"
    if cache.exists():
        hashes: np.ndarray = np.load(cache)
        # Shape, not just length: an older cache from a different hash size must
        # be recomputed rather than silently reused.
        if hashes.shape == (len(index), HASH_BYTES):
            return hashes
    hashes = phash_many(index["path"].astype(str).tolist())
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, hashes)
    return hashes


def load_dataset(name: str, embed_column: str = "path") -> Dataset:
    """Index, hashes and embeddings for one dataset."""
    index = load_index(name)
    return Dataset(
        name=name,
        index=index,
        hashes=load_hashes(name, index),
        embeddings=embed_index(index, CACHE_DIR / f"embed_{name}", column=embed_column),
    )


# ------------------------------------------------------------------- grouping


@dataclass(frozen=True, slots=True)
class Grouping:
    """Duplicate groups for one dataset, with the evidence behind them."""

    groups: pd.Series
    choice: ThresholdChoice
    n_pairs: int
    detector_breakdown: dict[str, int]

    def as_dict(self) -> dict[str, object]:
        return {
            "n_pairs": self.n_pairs,
            "detectors": self.detector_breakdown,
            "thresholds": self.choice.as_dict(),
        }


def build_grouping(
    dataset: Dataset,
    seed: int = 0,
    fallback_hamming: int = 4,
    fallback_cosine: float = 0.97,
) -> Grouping:
    """Select thresholds on a held-out validation slice, then group everything.

    The thresholds must not be chosen on data that later serves as test. So a
    provisional random split is drawn first, purely to isolate a validation
    slice, the thresholds are fitted there against the leaf map, and only then
    is the grouping applied to the whole index. The provisional split is thrown
    away; the real splits are drawn from the resulting groups.

    PlantDoc carries no leaf map, so its thresholds fall back to the values
    selected on PlantVillage. That is a documented transfer, not a fit, and it
    is recorded as such in the results.
    """
    labels = dataset.labels
    image_ids = dataset.image_ids
    normalised = dataset.embeddings.normalised()

    provisional = random_stratified_split(labels, seed=seed)
    val_mask = (provisional == "val").to_numpy()
    val_index = dataset.index[val_mask]

    try:
        choice = select_thresholds(
            val_index, dataset.hashes[val_mask], normalised[val_mask]
        )
    except ValueError:
        # No leaf-map coverage (PlantDoc, and any future dataset without one).
        # The thresholds are transferred from the PlantVillage fit and recorded
        # as a transfer, not a fit.
        choice = ThresholdChoice(
            hamming=fallback_hamming,
            cosine=fallback_cosine,
            validation_score=PairScore.rejected(),
            grid=[],
        )

    pairs, breakdown = duplicate_pairs(
        image_ids, dataset.hashes, normalised, choice.hamming, choice.cosine
    )
    return Grouping(
        groups=build_groups(image_ids, pairs),
        choice=choice,
        n_pairs=len(pairs),
        detector_breakdown=breakdown,
    )


def load_grouping(
    dataset: Dataset,
    seed: int = 0,
    fallback_hamming: int = 4,
    fallback_cosine: float = 0.97,
    force: bool = False,
) -> Grouping:
    """``build_grouping`` with an on-disk cache.

    Every experiment after the first shares one grouping per dataset. Recomputing
    it per run would be wasteful and, worse, would let two experiments end up on
    slightly different groupings and stop being comparable.
    """
    groups_path = CACHE_DIR / f"groups_{dataset.name}.csv"
    meta_path = CACHE_DIR / f"groups_{dataset.name}.json"

    if not force and groups_path.exists() and meta_path.exists():
        stored = pd.read_csv(groups_path, index_col="image_id")["group_id"]
        if set(stored.index) == set(dataset.image_ids):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            thresholds = meta["thresholds"]
            return Grouping(
                groups=stored.reindex(dataset.image_ids),
                choice=ThresholdChoice(
                    hamming=int(thresholds["hamming"]),
                    cosine=float(thresholds["cosine"]),
                    validation_score=PairScore(**thresholds["validation"]),
                    grid=thresholds["grid"],
                ),
                n_pairs=int(meta["n_pairs"]),
                detector_breakdown=dict(meta["detectors"]),
            )

    grouping = build_grouping(dataset, seed, fallback_hamming, fallback_cosine)
    groups_path.parent.mkdir(parents=True, exist_ok=True)
    grouping.groups.rename_axis("image_id").to_frame("group_id").to_csv(groups_path)
    write_json(grouping.as_dict(), meta_path)
    return grouping


def subsample_by_group(
    index: pd.DataFrame, groups: pd.Series, fraction: float, seed: int
) -> pd.DataFrame:
    """Take a fraction of the data by sampling whole groups, stratified by class.

    Group-aware even for the smoke test: a subsample that split a duplicate group
    would make the smoke run exercise a different pipeline than the real one.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must lie in (0, 1], got {fraction}")
    if fraction == 1:
        return index

    rng = np.random.default_rng(seed)
    keys = index["image_id"].astype(str)
    frame = pd.DataFrame(
        {"image_id": keys.to_numpy(), "label": index["label"].astype(str).to_numpy()}
    )
    frame["group_id"] = keys.map(groups).to_numpy()

    keep: set[str] = set()
    for _, rows in frame.groupby("label"):
        group_ids = rows["group_id"].unique()
        rng.shuffle(group_ids)
        take = max(1, round(len(group_ids) * fraction))
        keep.update(group_ids[:take])

    return index[frame["group_id"].isin(keep).to_numpy()].reset_index(drop=True)


# -------------------------------------------------------------------- splitting


def make_split(
    dataset_name: str,
    labels: pd.Series,
    strategy: str,
    seed: int,
    groups: pd.Series | None = None,
) -> pd.Series:
    """Draw a split. ``strategy`` is ``random`` (experiment 1 only) or ``grouped``."""
    fractions = PLANTDOC_FRACTIONS if dataset_name == "plantdoc" else DEFAULT_FRACTIONS

    if strategy == "random":
        return random_stratified_split(labels, seed=seed, fractions=fractions)
    if strategy == "grouped":
        if groups is None:
            raise ValueError("a grouped split needs groups")
        return grouped_stratified_split(labels, groups, seed=seed, fractions=fractions)
    raise ValueError(f"unknown split strategy {strategy!r}")


def attach_split(
    index: pd.DataFrame, assignment: pd.Series, groups: pd.Series | None = None
) -> pd.DataFrame:
    """Return ``index`` with ``split`` and ``group_id`` columns joined on image id."""
    out = index.copy()
    keys = out["image_id"].astype(str)
    out["split"] = keys.map(assignment).to_numpy()
    out["group_id"] = keys.map(groups).to_numpy() if groups is not None else keys.to_numpy()
    return out


def write_split_artifact(frame: pd.DataFrame, path: Path) -> None:
    """Persist a split so ``tests/test_leakage.py`` can check it independently."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[["image_id", "label", "split", "group_id"]].to_csv(path, index=False)


def coverage_report(index: pd.DataFrame) -> dict[str, float | int]:
    return leaf_map_coverage(index)


def write_json(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", "utf-8")
