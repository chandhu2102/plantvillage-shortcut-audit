"""Experiment 6: where the model looks, in domain and out.

Three grids, chosen so the pictures answer questions rather than decorate:

``in_domain_correct``
    PlantVillage test images the model gets right. The reference for what
    "looking at the lesion" is supposed to look like.
``out_of_domain_wrong``
    PlantDoc images of the *same* crop and disease that the model gets wrong,
    paired with the in-domain example wherever both exist. Matching the pairs by
    class is what makes the comparison informative — an arbitrary failure case
    would only show that field photographs look different.
``background_model``
    The background-only model's maps drawn over the *full* colour image. That
    model never saw a leaf during training, so wherever its attention lands is
    where the shortcut lives.

Attribution is computed for the predicted class. Where the model is wrong, a
second map for the true class is also drawn, which shows whether the evidence
was present and ignored or absent altogether.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.attribution.gradcam import GradCAM, overlay, resolve_layer
from src.config import Config
from src.data.labels import load_label_map
from src.features.embeddings import IMAGENET_MEAN, IMAGENET_STD, eval_transform, pick_device
from src.models.train import TrainConfig, load_model
from src.pipeline import attach_split, load_dataset, load_grouping, make_split, write_json


def run(config: Config, verbose: bool = True) -> dict[str, Any]:
    say = print if verbose else (lambda *_: None)
    config.write_provenance()
    out_dir = config.results_dir
    grid_dir = out_dir / "gradcam"
    grid_dir.mkdir(parents=True, exist_ok=True)

    source_run = str(config.require("source_run"))
    source_dir = out_dir.parent / source_run
    seed = next(
        (s for s in config.seeds if (source_dir / f"model_seed{s}.pt").exists()),
        None,
    )
    if seed is None:
        raise FileNotFoundError(
            f"no trained model under {source_dir}. Run: "
            f"python -m src.run --config configs/{source_run}.yaml"
        )

    train_cfg = TrainConfig(**_train_kwargs(dict(config.get("train", {}))))
    model, label_to_idx = load_model(source_dir / f"model_seed{seed}.pt")
    device = pick_device()
    model.to(device)

    label_map = load_label_map()
    space = str(config.get("label_space", "shared_27"))
    mapping = label_map.plantdoc_to_pv(space)  # type: ignore[arg-type]
    per_class = int(config.get("n_examples_per_class", 2))

    lab = _lab_examples(source_dir, seed, per_class)
    field = _field_examples(config, model, label_to_idx, mapping, train_cfg, per_class, say)
    matched = _match_by_class(lab, field)
    say(f"matched {len(matched)} class(es) with both an in-domain hit and a field miss")

    summary: dict[str, Any] = {
        "name": config.name,
        "config_hash": config.hash,
        "source_run": source_run,
        "seed": seed,
        "n_in_domain_correct": len(lab),
        "n_out_of_domain_wrong": len(field),
        "matched_classes": sorted(matched),
        "grids": {},
    }

    repo_root = out_dir.parent.parent
    layer = resolve_layer(model, str(config.get("target_layer", "layer4")))
    with GradCAM(model, layer) as cam:
        if not lab.empty:
            target = grid_dir / "in_domain_correct.png"
            _draw_grid(
                cam, model, lab, label_to_idx, train_cfg, device, target, "in domain, correct"
            )
            summary["grids"]["in_domain_correct"] = str(target.relative_to(repo_root))
        if not field.empty:
            target = grid_dir / "out_of_domain_wrong.png"
            _draw_grid(
                cam, model, field, label_to_idx, train_cfg, device, target, "field, wrong",
                also_true_class=True,
            )
            summary["grids"]["out_of_domain_wrong"] = str(target.relative_to(repo_root))

    background_run = config.get("background_run")
    if background_run:
        drawn = _background_grid(config, str(background_run), lab, train_cfg, device, grid_dir, say)
        if drawn is not None:
            summary["grids"]["background_model"] = str(drawn.relative_to(repo_root))

    write_json(summary, out_dir / "summary.json")
    say(f"wrote {grid_dir}")
    return summary


# ----------------------------------------------------------------- selection


def _lab_examples(source_dir: Path, seed: int, per_class: int) -> pd.DataFrame:
    """In-domain test images the model got right, with their file paths."""
    predictions = pd.read_csv(source_dir / f"predictions_seed{seed}.csv")
    correct = predictions[predictions["y_true"] == predictions["y_pred"]]
    picked = correct.groupby("y_true", group_keys=False).head(per_class)
    index = load_dataset("plantvillage").index
    return picked.merge(index[["image_id", "path"]], on="image_id", how="inner")


def _field_examples(
    config: Config,
    model: Any,
    label_to_idx: dict[str, int],
    mapping: dict[str, str],
    train_cfg: TrainConfig,
    per_class: int,
    say: Any,
) -> pd.DataFrame:
    """Field test images of an aligned class that the model gets wrong."""
    from src.models.train import predict

    plantdoc = load_dataset("plantdoc")
    grouping = load_grouping(plantdoc)
    keys = plantdoc.index["image_id"].astype(str)
    labels = pd.Series(plantdoc.index["label"].astype(str).to_numpy(), index=keys)
    groups = grouping.groups.reindex(keys)
    assignment = make_split("plantdoc", labels, "grouped", seed=config.seeds[0], groups=groups)

    field = attach_split(plantdoc.index, assignment, groups)
    field = field[(field["split"] == "test") & field["label"].isin(mapping)].reset_index(drop=True)
    if field.empty:
        return field

    class _AllZero(dict[str, int]):
        def __missing__(self, key: str) -> int:
            return 0

    logits, _ = predict(model, field, _AllZero(), train_cfg)
    idx_to_label = {i: label for label, i in label_to_idx.items()}
    field["y_true"] = field["label"].astype(str).map(mapping)
    field["y_pred"] = [idx_to_label[i] for i in logits.argmax(axis=1)]

    wrong = field[field["y_true"] != field["y_pred"]]
    say(f"field: {len(wrong):,} of {len(field):,} aligned test images misclassified")
    return wrong.groupby("y_true", group_keys=False).head(per_class).reset_index(drop=True)


def _match_by_class(lab: pd.DataFrame, field: pd.DataFrame) -> set[str]:
    if lab.empty or field.empty:
        return set()
    return set(lab["y_true"]) & set(field["y_true"])


# ------------------------------------------------------------------ drawing


def _load_batch(paths: list[str], image_size: int) -> tuple[torch.Tensor, list[np.ndarray]]:
    """Preprocessed tensor batch plus the matching displayable RGB crops."""
    transform = eval_transform(image_size)
    tensors, displays = [], []
    for path in paths:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            tensors.append(transform(rgb))
        displays.append(_denormalise(tensors[-1]))
    return torch.stack(tensors), displays


def _denormalise(tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    restored = (tensor * std + mean).clamp(0, 1)
    return (restored.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def _draw_grid(
    cam: GradCAM,
    model: Any,
    frame: pd.DataFrame,
    label_to_idx: dict[str, int],
    train_cfg: TrainConfig,
    device: torch.device,
    path: Path,
    title: str,
    also_true_class: bool = False,
) -> None:
    """One row per example: the image, the map for the prediction, optionally
    the map for the true class."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = frame.head(12)
    batch, displays = _load_batch(frame["path"].astype(str).tolist(), train_cfg.image_size)
    batch = batch.to(device)

    predicted_idx = torch.tensor(
        [label_to_idx[label] for label in frame["y_pred"].astype(str)], device=device
    )
    predicted_maps = cam(batch, predicted_idx)
    true_maps = None
    if also_true_class:
        true_idx = torch.tensor(
            [label_to_idx.get(label, 0) for label in frame["y_true"].astype(str)], device=device
        )
        true_maps = cam(batch, true_idx)

    columns = 3 if also_true_class else 2
    figure, axes = plt.subplots(
        len(frame), columns, figsize=(3.1 * columns, 3.1 * len(frame)), squeeze=False
    )
    for row, (_, record) in enumerate(frame.iterrows()):
        axes[row][0].imshow(displays[row])
        axes[row][0].set_title(
            f"true: {_short(record['y_true'])}\npred: {_short(record['y_pred'])}", fontsize=8
        )
        axes[row][1].imshow(overlay(displays[row], predicted_maps[row]))
        axes[row][1].set_title("attention for the prediction", fontsize=8)
        if true_maps is not None:
            axes[row][2].imshow(overlay(displays[row], true_maps[row]))
            axes[row][2].set_title("attention for the true class", fontsize=8)
        for axis in axes[row]:
            axis.axis("off")

    figure.suptitle(f"Grad-CAM — {title}", fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(figure)


def _background_grid(
    config: Config,
    background_run: str,
    lab: pd.DataFrame,
    train_cfg: TrainConfig,
    device: torch.device,
    grid_dir: Path,
    say: Any,
) -> Path | None:
    """The background-only model's attention, drawn over full colour images.

    That model was trained on images with the leaf cut out, so it has never seen
    a leaf. Drawing its maps over the intact photograph shows what it was using
    instead.
    """
    source = config.results_dir.parent / background_run
    seed = next((s for s in config.seeds if (source / f"model_seed{s}.pt").exists()), None)
    if seed is None:
        say(f"  skipping background grid: {background_run} has not been run")
        return None

    model, label_to_idx = load_model(source / f"model_seed{seed}.pt")
    model.to(device)
    frame = lab.head(8).copy()
    frame["y_pred"] = frame["y_true"]  # explain the true class for this model

    path = grid_dir / "background_model.png"
    layer = resolve_layer(model, str(config.get("target_layer", "layer4")))
    with GradCAM(model, layer) as cam:
        _draw_grid(
            cam, model, frame, label_to_idx, train_cfg, device, path,
            "background-only model, shown the full image",
        )
    return path


def _short(label: str) -> str:
    return label.replace("___", " / ").replace("_", " ")[:42]


def _train_kwargs(train_cfg: dict[str, Any]) -> dict[str, Any]:
    allowed = {"backbone", "image_size", "batch_size", "num_workers"}
    return {k: v for k, v in train_cfg.items() if k in allowed}
