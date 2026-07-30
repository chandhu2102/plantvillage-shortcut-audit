"""Build a flat image index over both datasets.

Everything downstream — splitting, deduplication, feature extraction, training —
consumes this index rather than walking directories, so that the set of images
under analysis is decided exactly once and is inspectable as a table.

Columns
-------
image_id        stable identifier, unique across both datasets
dataset         ``plantvillage`` | ``plantdoc``
label           class name in that dataset's own namespace
path            path to the image used for training (color for PlantVillage)
path_segmented  PlantVillage only: the background-removed twin
join_key        PlantVillage only: filename stem shared by the two variants
leaf_id         PlantVillage only: leaf identity from leaf-map.json, or None
orig_split      PlantDoc only: ``train``/``test`` as shipped upstream
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pandas as pd

from src.data.constants import PLANTDOC_CLASSES, PLANTVILLAGE_CLASSES, SEGMENTED_SUFFIX

IMAGE_SUFFIXES: Final[frozenset[str]] = frozenset({".jpg", ".jpeg", ".png"})

INDEX_COLUMNS: Final[tuple[str, ...]] = (
    "image_id",
    "dataset",
    "label",
    "path",
    "path_segmented",
    "join_key",
    "leaf_id",
    "orig_split",
)


def join_key(filename: str) -> str:
    """Full stem, with the segmented variant's ``_final_masked`` suffix removed."""
    stem = Path(filename).stem
    if stem.endswith(SEGMENTED_SUFFIX):
        stem = stem[: -len(SEGMENTED_SUFFIX)]
    return stem


def source_key(filename: str) -> str:
    """The part after ``___``: the source-photo code, e.g. ``RS_HL 1864``.

    The fallback join key. PlantVillage's two variants are not consistently
    named — every color file in ``Corn_(maize)___Common_rust_`` is missing the
    UUID prefix its segmented twin carries, and a handful of files elsewhere
    have the same problem in the other direction. The source-photo suffix
    survives in both, so it joins what the stem cannot.

    It is only a *fallback* because it is not always unique: 21 files across
    three classes share a suffix with another file under a different UUID —
    the same source photograph stored twice. Those are reported by the dedup
    stage rather than merged here.
    """
    return join_key(filename).split("___")[-1]


def leaf_map_key(filename: str) -> str:
    """Reproduce the lookup key used by ``leaf-map.json``.

    Transcribed from the Hugging Face builder script for ``mohanty/PlantVillage``
    so that our keys line up with theirs: drop the ``_final_masked`` suffix, keep
    only the part after ``___``, cut at a trailing ``copy`` marker, drop the
    extension, lowercase.
    """
    identifier = Path(filename).name.replace(SEGMENTED_SUFFIX, "")
    if "___" in identifier:
        identifier = identifier.split("___")[-1]
    identifier = identifier.split("copy")[0]
    for suffix in (".jpg", ".JPG", ".png", ".PNG", ".jpeg", ".JPEG"):
        identifier = identifier.replace(suffix, "")
    return identifier.strip().lower()


def load_leaf_map(path: Path) -> dict[str, list[str]]:
    """Load ``leaf-map.json``: lookup key -> list of ``"<class>:::<leaf number>"``."""
    with path.open(encoding="utf-8") as fh:
        raw: dict[str, list[str]] = json.load(fh)
    return raw


def _resolve_leaf_id(
    leaf_map: dict[str, list[str]], filename: str, plantvillage_class: str
) -> str | None:
    """Leaf identity for one image, or None where the map cannot decide.

    A minority of keys (about 5%) carry two or three candidate leaf identities.
    Where exactly one candidate belongs to the image's own class we take it;
    where the ambiguity survives we return None rather than guess. The map is
    only ever used as a cross-check on our own clustering, so an unresolved
    entry costs coverage, not correctness.
    """
    candidates = leaf_map.get(leaf_map_key(filename))
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    same_class = [c for c in candidates if c.split(":::")[0] == plantvillage_class]
    return same_class[0] if len(same_class) == 1 else None


def _images_in(directory: Path) -> Iterator[Path]:
    if not directory.is_dir():
        return
    for path in sorted(directory.iterdir(), key=lambda p: p.name):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def build_plantvillage_index(root: Path, leaf_map_path: Path | None = None) -> pd.DataFrame:
    """Index PlantVillage, joining each color image to its segmented twin.

    Args:
        root: the ``data/plantvillage`` directory (containing ``raw/``).
        leaf_map_path: optional ``leaf-map.json``; without it ``leaf_id`` is None
            throughout, which only disables the dedup cross-check.

    Raises:
        FileNotFoundError: if the color tree is missing.
        ValueError: if any color image has no segmented counterpart under either
            join key. Experiment 3 compares conditions over an identical image
            set, so a partial join must fail loudly here rather than quietly
            shrink one condition.
    """
    color_root = root / "raw" / "color"
    segmented_root = root / "raw" / "segmented"
    if not color_root.is_dir():
        raise FileNotFoundError(f"missing {color_root}; run scripts/fetch_data.py")

    leaf_map = load_leaf_map(leaf_map_path) if leaf_map_path and leaf_map_path.exists() else {}

    rows: list[dict[str, object]] = []
    missing_twins: list[str] = []

    for cls in PLANTVILLAGE_CLASSES:
        segmented = list(_images_in(segmented_root / cls))
        by_stem = {join_key(p.name): p for p in segmented}
        # The fallback index only holds source keys that identify one file
        # unambiguously; an ambiguous one must not silently pick a twin.
        source_counts = Counter(source_key(p.name) for p in segmented)
        by_source = {
            source_key(p.name): p for p in segmented if source_counts[source_key(p.name)] == 1
        }

        for path in _images_in(color_root / cls):
            key = join_key(path.name)
            twin = by_stem.get(key) or by_source.get(source_key(path.name))
            if twin is None:
                missing_twins.append(f"{cls}/{path.name}")
                continue
            rows.append(
                {
                    "image_id": f"pv:{cls}:{key}",
                    "dataset": "plantvillage",
                    "label": cls,
                    "path": str(path),
                    "path_segmented": str(twin),
                    "join_key": key,
                    "leaf_id": _resolve_leaf_id(leaf_map, path.name, cls),
                    "orig_split": None,
                }
            )

    if missing_twins:
        raise ValueError(
            f"{len(missing_twins)} color images have no segmented twin, e.g. "
            f"{missing_twins[:3]}. Re-run scripts/fetch_data.py --verify-only."
        )

    frame = pd.DataFrame(rows, columns=list(INDEX_COLUMNS))
    duplicated = frame["image_id"].duplicated()
    if duplicated.any():
        raise ValueError(
            f"duplicate image ids in PlantVillage index: "
            f"{frame.loc[duplicated, 'image_id'].tolist()[:3]}"
        )
    return frame


def build_plantdoc_index(root: Path) -> pd.DataFrame:
    """Index PlantDoc, recording but not honouring its upstream train/test split.

    The upstream split is kept in ``orig_split`` for reference only. It is not
    group-safe — the images are bounding-box crops and several crops routinely
    come from one source photograph — so we pool and re-split under grouping.
    """
    if not (root / "train").is_dir():
        raise FileNotFoundError(f"missing {root / 'train'}; run scripts/fetch_data.py")

    rows: list[dict[str, object]] = []
    for split in ("train", "test"):
        for cls in PLANTDOC_CLASSES:
            for path in _images_in(root / split / cls):
                rows.append(
                    {
                        "image_id": f"pd:{cls}:{split}:{path.stem}",
                        "dataset": "plantdoc",
                        "label": cls,
                        "path": str(path),
                        "path_segmented": None,
                        "join_key": None,
                        "leaf_id": None,
                        "orig_split": split,
                    }
                )

    frame = pd.DataFrame(rows, columns=list(INDEX_COLUMNS))
    duplicated = frame["image_id"].duplicated()
    if duplicated.any():
        raise ValueError(f"duplicate image ids in PlantDoc index: {frame.loc[duplicated, 'path']}")
    return frame


def leaf_map_coverage(index: pd.DataFrame) -> dict[str, float | int]:
    """How much of the PlantVillage index the leaf map actually resolves.

    Reported in the README: the map covers roughly three quarters of the files
    and misses several classes entirely, which is why it cross-checks our
    clustering instead of replacing it.
    """
    pv = index[index["dataset"] == "plantvillage"]
    resolved = pv["leaf_id"].notna()
    return {
        "images": len(pv),
        "resolved": int(resolved.sum()),
        "fraction": float(resolved.mean()) if len(pv) else 0.0,
        "distinct_leaf_ids": int(pv.loc[resolved, "leaf_id"].nunique()),
        "classes_with_any_coverage": int(pv.loc[resolved, "label"].nunique()),
    }
