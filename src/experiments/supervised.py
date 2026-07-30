"""The supervised runs: experiments 1, 2 and 3.

All three are the same procedure with different inputs, which is the point —
holding the model, the recipe and the metric fixed is what makes the differences
between them interpretable:

* experiment 1 changes the *split* to the naive random one;
* experiment 3 changes the *images* to a background ablation;
* everything else stays put.

Each run trains once per seed, evaluates on the test split once, and writes
per-seed and aggregated metrics plus the split artifact the leakage test reads.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import Config
from src.data.conditions import DERIVED, ConditionReport, common_subset, materialise
from src.data.splits import assert_no_group_spans_splits, count_groups_crossing
from src.evaluate.metrics import (
    accuracy,
    bootstrap_macro_f1,
    confusion,
    macro_f1,
    per_class_table,
    permutation_null_macro_f1,
    summarise_seeds,
)
from src.models.train import TrainConfig, finetune, predict, save_model
from src.pipeline import (
    CONDITION_CACHE,
    attach_split,
    load_dataset,
    load_grouping,
    make_split,
    subsample_by_group,
    write_json,
    write_split_artifact,
)


@dataclass(frozen=True, slots=True)
class SeedRun:
    """One seed's outcome."""

    seed: int
    macro_f1: float
    accuracy: float
    val_macro_f1: float
    best_epoch: int
    n_train: int
    n_test: int


def run(config: Config, verbose: bool = True) -> dict[str, Any]:
    """Train and evaluate under one config, across all its seeds."""
    say = print if verbose else (lambda *_: None)
    config.write_provenance()
    out_dir = config.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = str(config.get("dataset", "plantvillage"))
    condition = str(config.get("condition", "color"))
    strategy = str(config.get("split", "grouped"))
    train_cfg = dict(config.get("train", {}))
    dedup_cfg = dict(config.get("dedup", {}))
    eval_cfg = dict(config.get("evaluate", {}))

    say(f"[{config.name}] dataset={dataset_name} condition={condition} split={strategy}")

    dataset = load_dataset(dataset_name)
    grouping = load_grouping(
        dataset,
        fallback_similarity_cut=float(dedup_cfg.get("fallback_similarity_cut", 0.80)),
    )
    say(
        f"  grouping: {grouping.n_pairs:,} duplicate pairs, "
        f"{grouping.groups.nunique():,} groups "
        f"(capture-run cut {grouping.choice.similarity_cut}, "
        f"validation ARI vs leaf map {grouping.choice.validation_ari:.3f})"
    )

    index, condition_reports = _prepare_images(config, dataset.index, condition, say)

    subsample = config.get("subsample")
    if subsample:
        index = subsample_by_group(index, grouping.groups, float(subsample), seed=0)
        say(f"  subsampled to {len(index):,} images ({float(subsample):.0%})")

    labels = sorted(index["label"].astype(str).unique())
    groups = grouping.groups.reindex(index["image_id"].astype(str))

    row_labels = pd.Series(
        index["label"].astype(str).to_numpy(), index=index["image_id"].astype(str), name="label"
    )
    train_config = TrainConfig(**_train_kwargs(train_cfg))

    seed_runs: list[SeedRun] = []
    per_seed_payload: list[dict[str, Any]] = []
    last_predictions: pd.DataFrame | None = None
    leakage: dict[str, int] | None = None

    for seed in config.seeds:
        say(f"  seed {seed}")
        assignment = make_split(
            dataset_name,
            row_labels,
            strategy,
            seed,
            groups if strategy == "grouped" else None,
        )
        split_frame = attach_split(index, assignment, groups)

        if strategy == "grouped":
            assert_no_group_spans_splits(assignment, groups)
        elif config.get("report_leakage") and leakage is None:
            # Experiment 1 only: measure how much this split leaks rather than
            # rejecting it. This is the count the naive number has to be read
            # against.
            leakage = count_groups_crossing(assignment, groups)
            say(
                f"    leakage: {leakage['groups_crossing']:,} duplicate groups straddle "
                f"the split; {leakage['test_images_with_a_train_twin']:,} test images "
                f"have a twin in train"
            )
        write_split_artifact(split_frame, out_dir / f"split_seed{seed}.csv")

        train_frame = split_frame[split_frame["split"] == "train"]
        val_frame = split_frame[split_frame["split"] == "val"]
        test_frame = split_frame[split_frame["split"] == "test"]

        seed_config = replace(train_config, seed=seed)
        result = finetune(
            train_frame, val_frame, labels, seed_config, progress=say if verbose else None
        )
        logits, truth_idx = predict(result.model, test_frame, result.label_to_idx, seed_config)
        y_pred = [labels[i] for i in logits.argmax(axis=1)]
        y_true = [labels[i] for i in truth_idx]

        seed_runs.append(
            SeedRun(
                seed=seed,
                macro_f1=macro_f1(y_true, y_pred, labels),
                accuracy=accuracy(y_true, y_pred),
                val_macro_f1=result.best_val_macro_f1,
                best_epoch=result.best_epoch,
                n_train=len(train_frame),
                n_test=len(test_frame),
            )
        )
        say(
            f"    test macro-F1 {seed_runs[-1].macro_f1:.4f}  "
            f"accuracy {seed_runs[-1].accuracy:.4f}"
        )

        predictions = pd.DataFrame(
            {
                "image_id": test_frame["image_id"].to_numpy(),
                "group_id": test_frame["group_id"].to_numpy(),
                "y_true": y_true,
                "y_pred": y_pred,
                "confidence": _softmax_max(logits),
            }
        )
        predictions.to_csv(out_dir / f"predictions_seed{seed}.csv", index=False)
        np.save(out_dir / f"logits_seed{seed}.npy", logits)
        save_model(result, out_dir / f"model_seed{seed}.pt")
        last_predictions = predictions

        per_seed_payload.append(
            {
                "seed": seed,
                "history": result.history,
                "split_sizes": split_frame["split"].value_counts().to_dict(),
            }
        )

    assert last_predictions is not None
    summary = _summarise(config, seed_runs, last_predictions, labels, eval_cfg, out_dir)
    if leakage is not None:
        summary["leakage_of_this_split"] = leakage
    summary["per_seed_detail"] = per_seed_payload
    summary["condition_reports"] = [r.as_dict() for r in condition_reports]
    summary["grouping"] = grouping.as_dict()
    summary["label_count"] = len(labels)
    write_json(summary, out_dir / "summary.json")

    say(f"  wrote {out_dir}")
    return summary


# ------------------------------------------------------------------- internals


def _train_kwargs(train_cfg: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "backbone",
        "image_size",
        "epochs",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "num_workers",
        "label_smoothing",
    }
    return {k: v for k, v in train_cfg.items() if k in allowed}


def _prepare_images(
    config: Config,
    index: pd.DataFrame,
    condition: str,
    say: Any,
) -> tuple[pd.DataFrame, list[ConditionReport]]:
    """Point the index at the right images, and restrict to the common subset.

    When ``restrict_to_common_subset`` is set, every derived condition is
    materialised so their intersection can be taken. Otherwise experiment 3
    would compare a condition scored on 54,305 images against one scored on
    fewer, and a difference in the test set would masquerade as an effect.
    """
    masking = dict(config.get("masking", {}))
    threshold = int(masking.get("background_threshold", 12))
    reports: list[ConditionReport] = []

    if config.get("restrict_to_common_subset"):
        frames = []
        for name in DERIVED:
            frame, report = materialise(index, name, CONDITION_CACHE, threshold)
            say(
                f"  condition {name}: {report.n_written:,}/{report.n_input:,} usable "
                f"(dropped {report.n_dropped_degenerate} degenerate, "
                f"{report.n_dropped_no_patch} without a background patch)"
            )
            frames.append(frame)
            reports.append(report)
        shared = common_subset(frames)
        index = index[index["image_id"].astype(str).isin(shared)].reset_index(drop=True)
        say(f"  common subset across all conditions: {len(index):,} images")

    frame, report = materialise(index, condition, CONDITION_CACHE, threshold)  # type: ignore[arg-type]
    reports.append(report)
    return frame, reports


def _softmax_max(logits: np.ndarray) -> np.ndarray:
    """Confidence of the predicted class, for the calibration reports."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentiated = np.exp(shifted)
    confidence: np.ndarray = (exponentiated / exponentiated.sum(axis=1, keepdims=True)).max(axis=1)
    return confidence


def _summarise(
    config: Config,
    seed_runs: list[SeedRun],
    predictions: pd.DataFrame,
    labels: list[str],
    eval_cfg: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Aggregate across seeds and write the per-class and confusion tables."""
    macro = summarise_seeds([r.macro_f1 for r in seed_runs])
    acc = summarise_seeds([r.accuracy for r in seed_runs])

    interval = bootstrap_macro_f1(
        predictions["y_true"],
        predictions["y_pred"],
        predictions["group_id"],
        labels,
        n_resamples=int(eval_cfg.get("bootstrap_resamples", 1000)),
        alpha=float(eval_cfg.get("bootstrap_alpha", 0.05)),
    )

    per_class_table(predictions["y_true"], predictions["y_pred"], labels).to_csv(
        out_dir / "per_class.csv", index=False
    )
    confusion(predictions["y_true"], predictions["y_pred"], labels).to_csv(
        out_dir / "confusion.csv"
    )
    pd.DataFrame([asdict(r) for r in seed_runs]).to_csv(out_dir / "per_seed.csv", index=False)

    summary: dict[str, Any] = {
        "name": config.name,
        "config_hash": config.hash,
        "seeds": [r.seed for r in seed_runs],
        "macro_f1": macro,
        "accuracy": acc,
        "macro_f1_bootstrap_last_seed": interval.as_dict("macro_f1"),
        "n_train": seed_runs[0].n_train,
        "n_test": seed_runs[0].n_test,
    }

    if config.get("report_permutation_null"):
        summary["permutation_null"] = permutation_null_macro_f1(
            predictions["y_true"],
            labels,
            n_permutations=int(eval_cfg.get("permutations", 20)),
        )
    return summary
