"""Materialise the four experiment-3 image conditions to disk.

The background conditions need a mask per image, and building masks with
morphological cleanup costs far more than reading a JPEG. Recomputing them every
epoch, for three seeds, would dominate the run. So each condition is written
once to a cache and the index is repointed at it.

Materialising also makes the conditions *auditable*: the dropped images are
counted and named, the leaf-area distribution is recorded, and the cached
pictures can be looked at to confirm the leaf really is gone.

Conditions
----------
``color``            the original image, unchanged
``segmented``        the shipped background-removed variant
``background_only``  color with the leaf zeroed; silhouette survives
``background_patch`` a square crop entirely outside the leaf; no silhouette
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pandas as pd
from PIL import Image

from src.data.masking import (
    DEFAULT_BACKGROUND_THRESHOLD,
    background_only,
    background_patch,
    describe_mask,
    leaf_mask,
    load_rgb,
)

Condition = Literal["color", "segmented", "background_only", "background_patch"]

CONDITIONS: Final[tuple[Condition, ...]] = (
    "color",
    "segmented",
    "background_only",
    "background_patch",
)
#: Conditions that are derived rather than shipped, and so need materialising.
DERIVED: Final[tuple[Condition, ...]] = ("background_only", "background_patch")


@dataclass(frozen=True, slots=True)
class ConditionReport:
    """What materialising one condition produced, and what it had to drop."""

    condition: str
    background_threshold: int
    n_input: int
    n_written: int
    n_dropped_degenerate: int
    n_dropped_no_patch: int
    leaf_fraction_p05: float
    leaf_fraction_median: float
    leaf_fraction_p95: float
    dropped_examples: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class _Outcome:
    image_id: str
    out_path: str | None
    leaf_fraction: float
    reason: str  # "", "degenerate", "no_patch"


def _render_one(
    row: tuple[str, str, str, str],
    condition: Condition,
    threshold: int,
    seed: int,
) -> _Outcome:
    """Build and write one derived image. Runs in a worker process."""
    image_id, color_path, segmented_path, out_path = row

    mask = leaf_mask(load_rgb(segmented_path), threshold=threshold)
    # Seed per image, not per run: the patch position must not depend on how
    # many images happened to be processed before this one, nor on which worker
    # picked it up. hashlib rather than hash(), which is salted per process.
    digest = hashlib.sha256(f"{seed}:{image_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    info = describe_mask(mask)

    if info.degenerate:
        return _Outcome(image_id, None, info.leaf_fraction, "degenerate")

    color = load_rgb(color_path)
    if condition == "background_only":
        rendered = background_only(color, mask)
    else:
        patch = background_patch(color, mask, rng)
        if patch is None:
            return _Outcome(image_id, None, info.leaf_fraction, "no_patch")
        rendered = patch

    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rendered).save(destination, quality=95)
    return _Outcome(image_id, out_path, info.leaf_fraction, "")


def condition_paths(index: pd.DataFrame, condition: Condition, cache_root: Path) -> pd.Series:
    """Where each row's image for ``condition`` lives (or would live)."""
    if condition == "color":
        return index["path"].astype(str)
    if condition == "segmented":
        return index["path_segmented"].astype(str)
    return index.apply(
        lambda row: str(cache_root / condition / str(row["label"]) / f"{row['join_key']}.jpg"),
        axis=1,
    )


def materialise(
    index: pd.DataFrame,
    condition: Condition,
    cache_root: Path,
    background_threshold: int = DEFAULT_BACKGROUND_THRESHOLD,
    seed: int = 0,
    workers: int = 6,
    force: bool = False,
) -> tuple[pd.DataFrame, ConditionReport]:
    """Return ``(index repointed at this condition, report)``.

    ``color`` and ``segmented`` ship with the dataset, so they only get their
    ``path`` column swapped. The two background conditions are rendered and
    cached.

    Images are dropped, never silently substituted:

    * a degenerate mask (almost all leaf, or almost none) is dropped from both
      background conditions;
    * an image with no leaf-free square of at least 48px is dropped from
      ``background_patch`` only.

    Dropping changes the evaluation set, so the counts go into the report and
    into the README. Comparisons across conditions are additionally made on the
    intersection of surviving images (see ``common_subset``) so that a
    difference in score is never a difference in which images were scored.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}, expected one of {CONDITIONS}")

    if condition not in DERIVED:
        out = index.copy()
        out["path"] = condition_paths(index, condition, cache_root)
        return out, ConditionReport(
            condition=condition,
            background_threshold=background_threshold,
            n_input=len(index),
            n_written=len(index),
            n_dropped_degenerate=0,
            n_dropped_no_patch=0,
            leaf_fraction_p05=float("nan"),
            leaf_fraction_median=float("nan"),
            leaf_fraction_p95=float("nan"),
            dropped_examples=(),
        )

    targets = condition_paths(index, condition, cache_root)
    todo = [
        (str(image_id), str(color), str(segmented), str(out))
        for image_id, color, segmented, out in zip(
            index["image_id"], index["path"], index["path_segmented"], targets, strict=True
        )
        if force or not Path(out).exists()
    ]

    outcomes: list[_Outcome] = []
    if todo:
        worker = partial(
            _render_one, condition=condition, threshold=background_threshold, seed=seed
        )
        with Pool(processes=workers) as pool:
            outcomes = list(pool.imap_unordered(worker, todo, chunksize=32))

    # Rows whose file already existed count as written.
    failed = {o.image_id: o for o in outcomes if o.out_path is None}
    out = index.copy()
    out["path"] = targets
    out = out[~out["image_id"].astype(str).isin(failed)].reset_index(drop=True)

    fractions = np.array([o.leaf_fraction for o in outcomes], dtype=float)
    report = ConditionReport(
        condition=condition,
        background_threshold=background_threshold,
        n_input=len(index),
        n_written=len(out),
        n_dropped_degenerate=sum(1 for o in failed.values() if o.reason == "degenerate"),
        n_dropped_no_patch=sum(1 for o in failed.values() if o.reason == "no_patch"),
        leaf_fraction_p05=_quantile(fractions, 0.05),
        leaf_fraction_median=_quantile(fractions, 0.5),
        leaf_fraction_p95=_quantile(fractions, 0.95),
        dropped_examples=tuple(sorted(failed)[:5]),
    )
    return out, report


def _quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(values, q)) if values.size else float("nan")


def common_subset(frames: Iterable[pd.DataFrame]) -> set[str]:
    """Image ids present in every condition.

    Experiment 3 compares four conditions. If ``background_patch`` drops 3% of
    images because the leaf fills the frame, comparing its score against
    ``color`` scored on the full set would confound the ablation with a change
    of test set. The headline comparison therefore runs on this intersection,
    with the full-set numbers reported alongside.
    """
    sets = [set(frame["image_id"].astype(str)) for frame in frames]
    if not sets:
        return set()
    return set.intersection(*sets)


def write_reports(reports: Iterable[ConditionReport], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([r.as_dict() for r in reports], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
