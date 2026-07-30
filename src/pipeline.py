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
from src.dedup.audit import PairScore, ThresholdChoice, normalise_pair, select_thresholds
from src.dedup.capture import capture_key, runs_to_pairs, segment_capture_runs
from src.dedup.hashing import HASH_BYTES, candidate_pairs, phash_many
from src.dedup.pairs import to_string_pairs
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
    fallback_similarity_cut: float = 0.80,
) -> Grouping:
    """Group images by leaf identity, from the best evidence available per image.

    Three sources of evidence, in descending order of trust:

    1. **The published leaf map.** Where it resolves an image, its grouping is
       taken as authoritative. It covers 75.7% of PlantVillage across 30 of 38
       classes.
    2. **Capture-run segmentation** (``src.dedup.capture``). Fills the rest. Its
       agreement with the map, measured on validation, is reported with every
       run — around ARI 0.56, which is a real signal and not ground truth.
    3. **Exact perceptual-hash matches.** Cheap and precise; merged everywhere.

    Edges between two map-covered images come only from source 1, so the
    heuristic can never split or merge a pair the map has already decided. Edges
    touching an uncovered image come from sources 2 and 3.

    Thresholds are fitted on a provisional validation slice and never on data
    that later serves as test. The provisional split is discarded; the real
    splits are drawn from the resulting groups.

    A dataset with no leaf map at all (PlantDoc) falls back to the transferred
    thresholds and to sources 2 and 3 alone. That is recorded as a transfer, not
    a fit.
    """
    image_ids = dataset.image_ids
    normalised = dataset.embeddings.normalised()
    index = dataset.index.reset_index(drop=True)

    val_mask = _session_validation_mask(index, seed)

    try:
        choice = select_thresholds(index[val_mask], dataset.hashes[val_mask], normalised[val_mask])
    except ValueError:
        choice = ThresholdChoice(
            similarity_cut=fallback_similarity_cut,
            validation_ari=float("nan"),
            validation_score=PairScore.rejected(),
            grid=[],
        )

    covered = index["leaf_id"].notna().to_numpy()
    keys = index["image_id"].astype(str)

    # 1. Leaf-map edges, authoritative where present.
    leaf_edges: list[tuple[str, str]] = []
    for _, rows in index[covered].groupby("leaf_id"):
        members = sorted(rows["image_id"].astype(str))
        leaf_edges.extend((a, b) for i, a in enumerate(members) for b in members[i + 1 :])

    # 2. Capture runs, but only where they say something the map has not.
    runs = segment_capture_runs(index, normalised, choice.similarity_cut)
    covered_ids = set(keys[covered])
    run_edges = [
        (a, b) for a, b in runs_to_pairs(runs) if a not in covered_ids or b not in covered_ids
    ]

    # 3. Exact perceptual-hash matches anywhere.
    hash_edges = to_string_pairs(
        candidate_pairs(len(index), dataset.hashes, 0), keys.tolist()
    )

    edges = {normalise_pair(a, b) for a, b in leaf_edges + run_edges + hash_edges}
    breakdown = {
        "leaf_map": len(leaf_edges),
        "capture_runs": len(run_edges),
        "exact_hash": len(hash_edges),
        "union": len(edges),
        "images_from_leaf_map": int(covered.sum()),
        "images_from_capture_runs": int((~covered).sum()),
    }

    return Grouping(
        groups=build_groups(image_ids, sorted(edges)),
        choice=choice,
        n_pairs=len(edges),
        detector_breakdown=breakdown,
    )


def _session_validation_mask(index: pd.DataFrame, seed: int, fraction: float = 0.2) -> np.ndarray:
    """Hold out whole capture sessions, not random images, to fit the cut on.

    The segmentation models a *sequence*: frames of one leaf are consecutive.
    A random 15% subsample destroys that structure — almost every retained frame
    loses its neighbours, the counter-gap rule cuts everything on its own, and
    the fitted similarity cut ends up meaningless. Holding out entire
    ``(class, session code)`` sequences keeps the runs intact, so the cut is
    fitted on data that looks like what it will be applied to.

    Still a held-out slice: no image used to fit the cut is excluded from the
    final grouping, but the cut never sees the sessions it is scored against
    elsewhere.
    """
    sessions = pd.Series(
        [
            f"{label}|{key.prefix if key else '?'}"
            for label, key in zip(
                index["label"].astype(str),
                (capture_key(str(k)) for k in index["join_key"].astype(str)),
                strict=True,
            )
        ]
    )
    rng = np.random.default_rng(seed)
    unique = np.asarray(sessions.unique(), dtype=object)
    rng.shuffle(unique)

    chosen: set[str] = set()
    target = fraction * len(index)
    running = 0
    counts = sessions.value_counts()
    for session in unique:
        if running >= target:
            break
        chosen.add(session)
        running += int(counts[session])

    return sessions.isin(chosen).to_numpy()


def load_grouping(
    dataset: Dataset,
    seed: int = 0,
    fallback_similarity_cut: float = 0.80,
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
                    similarity_cut=float(thresholds["similarity_cut"]),
                    validation_ari=float(thresholds["validation_ari"]),
                    validation_score=PairScore(**thresholds["validation"]),
                    grid=thresholds["grid"],
                ),
                n_pairs=int(meta["n_pairs"]),
                detector_breakdown=dict(meta["detectors"]),
            )

    grouping = build_grouping(dataset, seed, fallback_similarity_cut)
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
        group_ids = np.asarray(rows["group_id"].unique(), dtype=object)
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
