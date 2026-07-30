"""Experiment 5: how much field labelling would this actually need?

Fine-tunes the PlantVillage-trained model on increasing subsets of PlantDoc and
plots macro-F1 against the *absolute number of field labels*, because that is
the quantity someone deciding whether to fund an annotation effort cares about.

Three things are done deliberately rather than conveniently:

* subsets are drawn as whole duplicate groups, so a 5% subset cannot contain a
  near-duplicate of a test image;
* the curve starts at zero labels — the zero-shot point from experiment 4 — so
  the gain from field data is read against the right baseline;
* the pool is small. Roughly 1,500 images across 27 classes means the 1% point
  is about 15 labels and most classes are absent from it entirely. Classes
  absent from a subset keep their PlantVillage-trained weights and are still
  scored. The low-end points look bad for a real reason, and the per-point count
  of represented classes is reported so that is visible.

Most points use a linear probe on the fine-tuned backbone's features; one point
is additionally run as a full fine-tune so the probe-versus-fine-tune offset is
measured rather than assumed.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import Config
from src.data.labels import load_label_map
from src.evaluate.metrics import accuracy, bootstrap_macro_f1, macro_f1, summarise_seeds
from src.features.embeddings import EmbeddingCache, eval_transform, pick_device
from src.models.probe import fit_probe
from src.models.train import ImageFolderIndex, TrainConfig, finetune, load_model, predict
from src.pipeline import attach_split, load_dataset, load_grouping, make_split, write_json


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
    space = str(config.get("label_space", "shared_27"))
    space_labels = label_map.classes_in(space)  # type: ignore[arg-type]
    mapping = label_map.plantdoc_to_pv(space)  # type: ignore[arg-type]
    train_cfg = TrainConfig(**_train_kwargs(dict(config.get("train", {}))))

    splits = _plantdoc_splits(config, mapping, say)
    pool, test = splits["train"], splits["test"]
    say(f"field pool {len(pool):,} images / {pool['group_id'].nunique():,} groups, "
        f"test {len(test):,}")

    fractions = [float(f) for f in config.get("fractions", [0.01, 0.05, 0.10, 0.25, 0.50])]
    rows: list[dict[str, Any]] = []

    for seed in seeds:
        model, label_to_idx = load_model(source_dir / f"model_seed{seed}.pt")
        features = _FrozenBackbone(model, train_cfg)
        pool_vectors = features.embed(pool)
        test_vectors = features.embed(test)

        rows.append(
            _zero_shot_point(model, label_to_idx, test, space_labels, train_cfg, seed, say)
        )

        for fraction in fractions:
            subset = _sample_by_group(pool, fraction, seed)
            probe = fit_probe(
                pool_vectors[subset.index.to_numpy()],
                subset["pv_label"].astype(str).tolist(),
                space_labels,
                seed=seed,
            )
            predicted = probe.predict(test_vectors)
            rows.append(
                {
                    "seed": seed,
                    "fraction": fraction,
                    "n_labels": len(subset),
                    "n_classes_represented": subset["pv_label"].nunique(),
                    "method": "probe",
                    "macro_f1": macro_f1(test["pv_label"], predicted, space_labels),
                    "accuracy": accuracy(test["pv_label"], predicted),
                }
            )
            say(
                f"  seed {seed} {fraction:>5.0%} -> {len(subset):>4,} labels, "
                f"{subset['pv_label'].nunique():>2}/{len(space_labels)} classes present, "
                f"macro-F1 {rows[-1]['macro_f1']:.4f}"
            )

    calibration_point = config.get("finetune_calibration_point")
    if calibration_point:
        rows.extend(
            _finetune_calibration(
                config, splits, space_labels, float(calibration_point), seeds, train_cfg, say
            )
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "curve_points.csv", index=False)
    summary = _summarise(frame, test, space_labels, config, out_dir, say)
    write_json(summary, out_dir / "summary.json")
    _plot(frame, out_dir / "field_curve.png", len(space_labels))
    say(f"wrote {out_dir}")
    return summary


# ------------------------------------------------------------------ the data


def _plantdoc_splits(config: Config, mapping: dict[str, str], say: Any) -> dict[str, pd.DataFrame]:
    """Grouped PlantDoc splits, restricted to the shared label space."""
    plantdoc = load_dataset("plantdoc")
    grouping = load_grouping(plantdoc)
    keys = plantdoc.index["image_id"].astype(str)
    labels = pd.Series(plantdoc.index["label"].astype(str).to_numpy(), index=keys)
    groups = grouping.groups.reindex(keys)

    assignment = make_split("plantdoc", labels, "grouped", seed=config.seeds[0], groups=groups)
    field = attach_split(plantdoc.index, assignment, groups)
    field = field[field["label"].isin(mapping)].copy()
    field["pv_label"] = field["label"].astype(str).map(mapping)

    return {
        name: field[field["split"] == name].reset_index(drop=True)
        for name in ("train", "val", "test")
    }


def _sample_by_group(pool: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Stratified subset drawn as whole duplicate groups.

    Sampling images rather than groups would let a 5% subset contain a
    near-duplicate of a test image, which is the exact failure this project is
    about — it would show up as the field data helping more than it does.
    """
    rng = np.random.default_rng(seed)
    keep: set[str] = set()
    for _, rows in pool.groupby("pv_label"):
        group_ids = rows["group_id"].astype(str).unique()
        rng.shuffle(group_ids)
        take = max(1, round(len(group_ids) * fraction))
        keep.update(group_ids[:take])
    return pool[pool["group_id"].astype(str).isin(keep)]


# ----------------------------------------------------------------- the models


class _FrozenBackbone:
    """The fine-tuned model with its classifier removed, used as a feature map.

    Probing the *fine-tuned* backbone rather than raw ImageNet features is what
    makes this experiment answer the question asked: it measures what field
    labels add on top of PlantVillage pretraining, not what they add from
    scratch.
    """

    def __init__(self, model: nn.Module, config: TrainConfig) -> None:
        self._config = config
        self._device = pick_device()
        backbone = model
        backbone.fc = nn.Identity()
        self._model = backbone.to(self._device).eval()

    def embed(self, frame: pd.DataFrame) -> np.ndarray:
        loader = torch.utils.data.DataLoader(
            ImageFolderIndex(frame, _AllZero(), eval_transform(self._config.image_size)),
            batch_size=self._config.batch_size,
            shuffle=False,
            num_workers=self._config.num_workers,
        )
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for images, _ in loader:
                chunks.append(self._model(images.to(self._device)).float().cpu().numpy())
        return np.concatenate(chunks).astype(np.float32)


class _AllZero(dict[str, int]):
    def __missing__(self, key: str) -> int:
        return 0


def _zero_shot_point(
    model: nn.Module,
    label_to_idx: dict[str, int],
    test: pd.DataFrame,
    space_labels: tuple[str, ...],
    train_cfg: TrainConfig,
    seed: int,
    say: Any,
) -> dict[str, Any]:
    """The curve's left anchor: no field labels at all."""
    logits, _ = predict(model, test, _AllZero(), train_cfg)
    available = [label for label in space_labels if label in label_to_idx]
    columns = [label_to_idx[label] for label in available]
    predicted = [available[i] for i in logits[:, columns].argmax(axis=1)]

    point = {
        "seed": seed,
        "fraction": 0.0,
        "n_labels": 0,
        "n_classes_represented": 0,
        "method": "zero_shot",
        "macro_f1": macro_f1(test["pv_label"], predicted, space_labels),
        "accuracy": accuracy(test["pv_label"], predicted),
    }
    say(f"  seed {seed}  zero-shot -> macro-F1 {point['macro_f1']:.4f}")
    return point


def _finetune_calibration(
    config: Config,
    splits: dict[str, pd.DataFrame],
    space_labels: tuple[str, ...],
    fraction: float,
    seeds: list[int],
    train_cfg: TrainConfig,
    say: Any,
) -> list[dict[str, Any]]:
    """Run one fraction as a full fine-tune to measure the probe's offset.

    Without this, the curve would be a probe result quietly presented as if it
    were a fine-tune result. With it, the offset is a number in the summary.
    """
    say(f"\n  probe-vs-finetune calibration at {fraction:.0%}")
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        subset = _sample_by_group(splits["train"], fraction, seed)
        result = finetune(
            subset.assign(label=subset["pv_label"]),
            splits["val"].assign(label=splits["val"]["pv_label"]),
            space_labels,
            replace(train_cfg, seed=seed),
        )
        logits, truth = predict(
            result.model,
            splits["test"].assign(label=splits["test"]["pv_label"]),
            result.label_to_idx,
            replace(train_cfg, seed=seed),
        )
        predicted = [space_labels[i] for i in logits.argmax(axis=1)]
        rows.append(
            {
                "seed": seed,
                "fraction": fraction,
                "n_labels": len(subset),
                "n_classes_represented": subset["pv_label"].nunique(),
                "method": "finetune",
                "macro_f1": macro_f1(splits["test"]["pv_label"], predicted, space_labels),
                "accuracy": accuracy(splits["test"]["pv_label"], predicted),
            }
        )
        del truth
        say(f"    seed {seed} finetune macro-F1 {rows[-1]['macro_f1']:.4f}")
    return rows


# ------------------------------------------------------------------ reporting


def _summarise(
    frame: pd.DataFrame,
    test: pd.DataFrame,
    space_labels: tuple[str, ...],
    config: Config,
    out_dir: Path,
    say: Any,
) -> dict[str, Any]:
    points: list[dict[str, Any]] = []
    for key, rows in frame.groupby(["fraction", "method"]):
        fraction, method = key
        stats = summarise_seeds(rows["macro_f1"].tolist())
        points.append(
            {
                "fraction": float(str(fraction)),
                "method": str(method),
                "n_labels": int(rows["n_labels"].mean()),
                "n_classes_represented": float(rows["n_classes_represented"].mean()),
                "macro_f1": stats,
            }
        )
    points.sort(key=lambda p: (p["method"], p["fraction"]))

    offset = _probe_finetune_offset(frame)
    if offset is not None:
        say(
            f"\n  probe-vs-finetune offset at "
            f"{offset['fraction']:.0%}: {offset['difference']:+.4f} macro-F1 "
            f"(finetune {offset['finetune']:.4f}, probe {offset['probe']:.4f})"
        )

    return {
        "name": config.name,
        "config_hash": config.hash,
        "label_space": str(config.get("label_space", "shared_27")),
        "n_classes": len(space_labels),
        "n_test": len(test),
        "points": points,
        "probe_vs_finetune_offset": offset,
        "note": (
            "The PlantDoc training pool holds ~1,500 images across 27 classes, so the "
            "smallest fractions correspond to a few dozen labels and most classes are "
            "absent from them. n_classes_represented records how many classes each point "
            "actually saw."
        ),
    }


def _probe_finetune_offset(frame: pd.DataFrame) -> dict[str, float] | None:
    finetuned = frame[frame["method"] == "finetune"]
    if finetuned.empty:
        return None
    fraction = float(finetuned["fraction"].iloc[0])
    probe = frame[(frame["method"] == "probe") & (frame["fraction"] == fraction)]
    if probe.empty:
        return None
    return {
        "fraction": fraction,
        "probe": float(probe["macro_f1"].mean()),
        "finetune": float(finetuned["macro_f1"].mean()),
        "difference": float(finetuned["macro_f1"].mean() - probe["macro_f1"].mean()),
    }


def _plot(frame: pd.DataFrame, path: Path, n_classes: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4.5))
    for method, rows in frame.groupby("method"):
        grouped = rows.groupby("n_labels")["macro_f1"]
        mean, spread = grouped.mean(), grouped.std().fillna(0.0)
        axis.errorbar(
            mean.index,
            mean.to_numpy(),
            yerr=spread.to_numpy(),
            marker="o",
            capsize=3,
            label=str(method),
        )

    axis.set_xlabel("field labels used")
    axis.set_ylabel("macro-F1 on the PlantDoc grouped test split")
    axis.set_title(f"Field data needed to recover performance ({n_classes} shared classes)")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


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


__all__ = ["EmbeddingCache", "bootstrap_macro_f1", "run"]
