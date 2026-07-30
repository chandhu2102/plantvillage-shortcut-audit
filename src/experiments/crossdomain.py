"""Experiment 4: zero-shot lab-to-field, and whether the model knows it is wrong.

Takes the PlantVillage-trained model unchanged and runs it on PlantDoc. Two
things get reported that are usually left out:

**Both label spaces.** SHARED-27 includes three classes whose alignment is an
assumption forced by a coarser PlantDoc name; SHARED-24 drops them. The gap
between the two is the measurement uncertainty the label mapping introduces, and
it bounds how much the cross-domain number can be trusted.

**Calibration.** A model that fails out of domain while signalling low
confidence is deployable behind a threshold. One that is confidently wrong is
not, and that is the real risk. ECE, the confidence gap between correct and
incorrect predictions, and whether a temperature fitted in-domain still helps
out of domain, are all reported against the in-domain contrast.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import Config
from src.data.labels import load_label_map
from src.evaluate.calibration import apply_temperature, calibration_report, fit_temperature, softmax
from src.evaluate.metrics import (
    accuracy,
    bootstrap_macro_f1,
    confusion,
    macro_f1,
    per_class_table,
    summarise_seeds,
)
from src.models.train import TrainConfig, load_model, predict
from src.pipeline import attach_split, load_dataset, load_grouping, make_split, write_json


class _AllZero(dict[str, int]):
    """Label lookup that maps anything to 0.

    ``predict`` wants integer targets, but here the ground truth lives in the
    shared label space and is recovered separately. Only the logits are used.
    """

    def __missing__(self, key: str) -> int:
        return 0


def run(config: Config, verbose: bool = True) -> dict[str, Any]:
    say = print if verbose else (lambda *_: None)
    config.write_provenance()
    out_dir = config.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    source_run = str(config.require("source_run"))
    source_dir = out_dir.parent / source_run
    seeds = [s for s in config.seeds if (source_dir / f"model_seed{s}.pt").exists()]
    if not seeds:
        raise FileNotFoundError(
            f"no trained models under {source_dir}. Run: "
            f"python -m src.run --config configs/{source_run}.yaml"
        )

    label_map = load_label_map()
    train_cfg = TrainConfig(**_train_kwargs(dict(config.get("train", {}))))
    field_test = _plantdoc_test_split(config, say)

    # One forward pass per seed over the whole field test set; every label space
    # and logit mode is then a different way of reading the same logits.
    logits_by_seed: dict[int, np.ndarray] = {}
    label_to_idx: dict[str, int] = {}
    for seed in seeds:
        model, label_to_idx = load_model(source_dir / f"model_seed{seed}.pt")
        logits, _ = predict(model, field_test, _AllZero(), train_cfg)
        logits_by_seed[seed] = logits

    report: dict[str, Any] = {
        "name": config.name,
        "config_hash": config.hash,
        "source_run": source_run,
        "seeds": seeds,
        "n_field_test": len(field_test),
        "label_spaces": {},
    }

    for space in config.get("label_spaces", ["shared_27", "shared_24"]):
        space_labels = label_map.classes_in(space)
        mapping = label_map.plantdoc_to_pv(space)
        rows = field_test["label"].isin(mapping).to_numpy()
        subset = field_test[rows].reset_index(drop=True)
        truth = [mapping[label] for label in subset["label"].astype(str)]
        say(f"\n[{space}] {len(space_labels)} classes, {len(subset):,} field test images")

        space_entry: dict[str, Any] = {
            "n_classes": len(space_labels),
            "n_images": len(subset),
            "approximate_classes": list(label_map.approximate_classes()),
            "modes": {},
        }
        for mode in config.get("logit_modes", ["masked", "unrestricted"]):
            predictions_by_seed = {
                seed: _decode(logits_by_seed[seed][rows], label_to_idx, space_labels, mode)
                for seed in seeds
            }
            space_entry["modes"][mode] = _summarise_mode(
                predictions_by_seed, truth, subset, space_labels, space, mode, config, out_dir, say
            )
        report["label_spaces"][space] = space_entry

    _report_space_gap(report, say)
    last = seeds[-1]
    report["calibration"] = _calibration(
        config, source_dir, last, train_cfg, field_test, logits_by_seed[last], out_dir, say
    )
    write_json(report, out_dir / "summary.json")
    say(f"\nwrote {out_dir}")
    return report


# --------------------------------------------------------------- field split


def _plantdoc_test_split(config: Config, say: Any) -> pd.DataFrame:
    """PlantDoc pooled and re-split under grouping.

    Its shipped train/test split is not group-safe — the images are bounding-box
    crops and several routinely come from one photograph — so it is measured in
    the dedup audit and not inherited here.
    """
    plantdoc = load_dataset("plantdoc")
    grouping = load_grouping(plantdoc)
    keys = plantdoc.index["image_id"].astype(str)
    labels = pd.Series(plantdoc.index["label"].astype(str).to_numpy(), index=keys)
    groups = grouping.groups.reindex(keys)

    assignment = make_split("plantdoc", labels, "grouped", seed=config.seeds[0], groups=groups)
    field = attach_split(plantdoc.index, assignment, groups)
    test = field[field["split"] == "test"].reset_index(drop=True)
    say(f"PlantDoc grouped test split: {len(test):,} images of {len(field):,} pooled")
    return test


# ------------------------------------------------------------------- decoding


def _decode(
    logits: np.ndarray,
    label_to_idx: dict[str, int],
    space_labels: tuple[str, ...],
    mode: str,
) -> list[str]:
    """Turn 38-way logits into predictions in the shared label space.

    ``masked``
        Restrict the argmax to the aligned classes. The headline: can the model
        tell the aligned diseases apart when shown only those?
    ``unrestricted``
        Argmax over all 38 and map afterwards; a prediction outside the shared
        space becomes ``__unmapped__`` and scores as an error. This is what
        happens if the model is deployed exactly as trained, so it is reported
        alongside rather than quietly dropped.
    """
    if mode == "masked":
        available = [label for label in space_labels if label in label_to_idx]
        columns = [label_to_idx[label] for label in available]
        return [available[i] for i in logits[:, columns].argmax(axis=1)]
    if mode == "unrestricted":
        idx_to_label = {i: label for label, i in label_to_idx.items()}
        in_space = set(space_labels)
        return [
            idx_to_label[i] if idx_to_label[i] in in_space else "__unmapped__"
            for i in logits.argmax(axis=1)
        ]
    raise ValueError(f"unknown logit mode {mode!r}")


def _summarise_mode(
    predictions_by_seed: dict[int, list[str]],
    truth: list[str],
    subset: pd.DataFrame,
    space_labels: tuple[str, ...],
    space: str,
    mode: str,
    config: Config,
    out_dir: Path,
    say: Any,
) -> dict[str, Any]:
    macro = summarise_seeds(
        [macro_f1(truth, p, space_labels) for p in predictions_by_seed.values()]
    )
    acc = summarise_seeds([accuracy(truth, p) for p in predictions_by_seed.values()])
    last = predictions_by_seed[max(predictions_by_seed)]

    eval_cfg = dict(config.get("evaluate", {}))
    interval = bootstrap_macro_f1(
        truth,
        last,
        subset["group_id"].astype(str),
        space_labels,
        n_resamples=int(eval_cfg.get("bootstrap_resamples", 1000)),
        alpha=float(eval_cfg.get("bootstrap_alpha", 0.05)),
    )

    stem = f"{space}_{mode}"
    per_class_table(truth, last, space_labels).to_csv(
        out_dir / f"per_class_{stem}.csv", index=False
    )
    confusion(truth, last, space_labels).to_csv(out_dir / f"confusion_{stem}.csv")

    say(
        f"  {mode:<13} macro-F1 {macro['mean']:.4f} +/- {macro['std']:.4f}  "
        f"bootstrap {interval}  accuracy {acc['mean']:.4f}"
    )
    return {
        "macro_f1": macro,
        "accuracy": acc,
        "macro_f1_bootstrap_last_seed": interval.as_dict("macro_f1"),
    }


def _report_space_gap(report: dict[str, Any], say: Any) -> None:
    """State the SHARED-27 vs SHARED-24 gap as its own field.

    It bounds how far the cross-domain result can be trusted, so it belongs in
    the summary rather than being left for a reader to subtract.
    """
    spaces = report["label_spaces"]
    if not {"shared_27", "shared_24"} <= set(spaces):
        return
    for mode in spaces["shared_27"]["modes"]:
        if mode not in spaces["shared_24"]["modes"]:
            continue
        wide = spaces["shared_27"]["modes"][mode]["macro_f1"]["mean"]
        narrow = spaces["shared_24"]["modes"][mode]["macro_f1"]["mean"]
        report.setdefault("label_alignment_sensitivity", {})[mode] = {
            "shared_27": wide,
            "shared_24": narrow,
            "difference": narrow - wide,
        }
        say(
            f"  label-alignment sensitivity ({mode}): SHARED-27 {wide:.4f} vs "
            f"SHARED-24 {narrow:.4f} (difference {narrow - wide:+.4f})"
        )


# ---------------------------------------------------------------- calibration


def _calibration(
    config: Config,
    source_dir: Path,
    seed: int,
    train_cfg: TrainConfig,
    field_test: pd.DataFrame,
    field_logits: np.ndarray,
    out_dir: Path,
    say: Any,
) -> dict[str, Any]:
    """In-domain vs out-of-domain confidence, and whether temperature transfers.

    Both sides are scored over the model's own 38-way output rather than the
    masked shared space, because that is the distribution a deployed model
    actually emits, and because it keeps the two directly comparable.

    Field images whose true class is outside PlantVillage's label space cannot
    be "correct" under any prediction; they are excluded from the out-of-domain
    calibration so that the ECE measures confidence quality rather than the
    label spaces failing to line up.
    """
    n_bins = int(dict(config.get("evaluate", {})).get("calibration_bins", 15))
    model, label_to_idx = load_model(source_dir / f"model_seed{seed}.pt")
    label_map = load_label_map()
    result: dict[str, Any] = {"seed": seed, "n_bins": n_bins}

    # ---- in domain: the source run's own test split
    in_domain = pd.read_csv(source_dir / f"predictions_seed{seed}.csv")
    in_logits = np.load(source_dir / f"logits_seed{seed}.npy")
    in_truth = np.array([label_to_idx[label] for label in in_domain["y_true"].astype(str)])
    in_report, in_bins = calibration_report(softmax(in_logits), in_truth, n_bins)
    result["in_domain"] = in_report.as_dict()
    pd.DataFrame(in_bins).to_csv(out_dir / "calibration_bins_in_domain.csv", index=False)

    # ---- out of domain: PlantDoc, restricted to classes the model can express
    mapping = label_map.plantdoc_to_pv("shared_27")
    keep = field_test["label"].isin(mapping).to_numpy()
    field_truth = np.array(
        [label_to_idx[mapping[label]] for label in field_test.loc[keep, "label"].astype(str)]
    )
    ood_probabilities = softmax(field_logits[keep])
    ood_report, ood_bins = calibration_report(ood_probabilities, field_truth, n_bins)
    result["out_of_domain"] = ood_report.as_dict()
    pd.DataFrame(ood_bins).to_csv(out_dir / "calibration_bins_out_of_domain.csv", index=False)

    say(
        f"\n  calibration (38-way output, seed {seed}):\n"
        f"    in domain   ECE {in_report.ece:.4f}  accuracy {in_report.accuracy:.4f}  "
        f"confidence {in_report.mean_confidence_correct:.3f} right / "
        f"{in_report.mean_confidence_incorrect:.3f} wrong\n"
        f"    field       ECE {ood_report.ece:.4f}  accuracy {ood_report.accuracy:.4f}  "
        f"confidence {ood_report.mean_confidence_correct:.3f} right / "
        f"{ood_report.mean_confidence_incorrect:.3f} wrong"
    )

    # ---- does a temperature fitted in domain still help out of domain?
    temperature = _fit_temperature_on_validation(source_dir, seed, model, label_to_idx, train_cfg)
    if temperature is not None:
        scaled_in, _ = calibration_report(
            apply_temperature(in_logits, temperature), in_truth, n_bins
        )
        scaled_ood, _ = calibration_report(
            apply_temperature(field_logits[keep], temperature), field_truth, n_bins
        )
        result["temperature"] = {
            "value": temperature,
            "fitted_on": "plantvillage_val",
            "in_domain_ece_before": in_report.ece,
            "in_domain_ece_after": scaled_in.ece,
            "out_of_domain_ece_before": ood_report.ece,
            "out_of_domain_ece_after": scaled_ood.ece,
        }
        say(
            f"    temperature {temperature:.3f} fitted on PlantVillage val: "
            f"ECE {in_report.ece:.4f}->{scaled_in.ece:.4f} in domain, "
            f"{ood_report.ece:.4f}->{scaled_ood.ece:.4f} in the field"
        )
    return result


def _fit_temperature_on_validation(
    source_dir: Path,
    seed: int,
    model: Any,
    label_to_idx: dict[str, int],
    train_cfg: TrainConfig,
) -> float | None:
    """Fit the temperature on the source run's validation split. Never on test."""
    split_path = source_dir / f"split_seed{seed}.csv"
    if not split_path.exists():
        return None
    split = pd.read_csv(split_path)
    val_ids = set(split.loc[split["split"] == "val", "image_id"].astype(str))
    if not val_ids:
        return None

    index = load_dataset("plantvillage").index
    val = index[index["image_id"].astype(str).isin(val_ids)].reset_index(drop=True)
    logits, truth = predict(model, val, label_to_idx, train_cfg)
    return fit_temperature(logits, truth)


def _train_kwargs(train_cfg: dict[str, Any]) -> dict[str, Any]:
    allowed = {"backbone", "image_size", "batch_size", "num_workers"}
    return {k: v for k, v in train_cfg.items() if k in allowed}
