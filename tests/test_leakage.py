"""The leakage guarantee, checked against what runs actually wrote to disk.

``test_splits.py`` checks the splitting logic on synthetic data. This file
checks the artifacts: it re-reads every ``split_seed*.csv`` any experiment has
produced and asserts that no duplicate group spans train, val and test.

That separation is the point. A bug in the split writer, a config that forgets
to pass groups, or a hand-edited artifact would all pass the logic tests and
fail here. The check is independent of the code that produced the files — it
only reads the columns.

Experiment 1 is the deliberate exception: its whole purpose is to run the naive
random split, so its artifacts are expected to leak and are asserted to leak,
which is itself worth pinning down.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.splits import SPLITS, assert_no_group_spans_splits, count_groups_crossing

RESULTS = Path(__file__).resolve().parents[1] / "results"

#: Runs whose splits are meant to leak. Everything else must not.
NAIVE_RUNS = {"exp1_naive_random"}

REQUIRED_COLUMNS = {"image_id", "label", "split", "group_id"}


def _split_artifacts() -> list[Path]:
    return sorted(RESULTS.glob("*/split_seed*.csv"))


def _grouped_artifacts() -> list[Path]:
    return [p for p in _split_artifacts() if p.parent.name not in NAIVE_RUNS]


def test_some_artifacts_exist_once_experiments_have_run() -> None:
    """A silent 'no files, all tests pass' would defeat the whole file."""
    if not RESULTS.exists() or not _split_artifacts():
        pytest.skip("no experiments have been run yet")
    assert _split_artifacts()


@pytest.mark.parametrize("path", _split_artifacts(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_artifact_is_well_formed(path: Path) -> None:
    frame = pd.read_csv(path)
    assert set(frame.columns) >= REQUIRED_COLUMNS, f"{path} is missing columns"
    assert not frame["image_id"].duplicated().any(), "an image appears twice in one split file"
    assert frame["split"].notna().all(), "an image has no split"
    assert set(frame["split"]) <= set(SPLITS), f"unexpected split names in {path}"
    assert frame["group_id"].notna().all(), "an image has no group"


@pytest.mark.parametrize("path", _grouped_artifacts(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_no_duplicate_group_spans_splits(path: Path) -> None:
    """The project's central methodological guarantee, on the real artifacts."""
    frame = pd.read_csv(path)
    assert_no_group_spans_splits(frame["split"], frame["group_id"])


@pytest.mark.parametrize("path", _grouped_artifacts(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_no_test_image_has_a_training_twin(path: Path) -> None:
    """Stated the other way round, because that is the failure people care about."""
    frame = pd.read_csv(path)
    counts = count_groups_crossing(frame["split"], frame["group_id"])
    assert counts["test_images_with_a_train_twin"] == 0
    assert counts["groups_crossing"] == 0


@pytest.mark.parametrize("path", _grouped_artifacts(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_split_is_non_empty(path: Path) -> None:
    frame = pd.read_csv(path)
    for split in SPLITS:
        assert (frame["split"] == split).any(), f"{path} has no {split} rows"


def test_the_naive_baseline_really_does_leak() -> None:
    """Experiment 1 must reproduce the leaky protocol, not accidentally fix it.

    If this ever passes cleanly, experiment 1 has stopped measuring the thing it
    exists to measure and the reported drop in experiment 2 would be understated.
    """
    naive = [p for p in _split_artifacts() if p.parent.name in NAIVE_RUNS]
    if not naive:
        pytest.skip("the naive baseline has not been run yet")

    for path in naive:
        frame = pd.read_csv(path)
        counts = count_groups_crossing(frame["split"], frame["group_id"])
        assert counts["groups_crossing"] > 0, f"{path} unexpectedly has no leakage"


def test_grouped_and_naive_runs_cover_the_same_images() -> None:
    """The drop between experiments 1 and 2 must come from the split, not the data.

    If the two runs were scored over different image sets, the difference would
    confound leakage with a change of dataset.
    """
    naive = RESULTS / "exp1_naive_random" / "split_seed0.csv"
    grouped = RESULTS / "exp2_grouped" / "split_seed0.csv"
    if not (naive.exists() and grouped.exists()):
        pytest.skip("both experiment 1 and experiment 2 must have been run")

    left = set(pd.read_csv(naive)["image_id"])
    right = set(pd.read_csv(grouped)["image_id"])
    assert left == right, f"{len(left ^ right)} images differ between the two runs"
