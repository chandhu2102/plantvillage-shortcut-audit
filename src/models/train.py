"""Training: full fine-tune for the headline conditions, linear probe for curves.

The fine-tune recipe is deliberately ordinary — ImageNet-pretrained ResNet-18,
resize-crop and horizontal flip, AdamW, cosine schedule, no class weighting.
Making it clever would undermine the point: experiment 1 has to reproduce the
number the literature actually reports, and every later experiment has to be
comparable to it. Anything that would attack the background shortcut on its own
(strong colour jitter, background randomisation) is deliberately absent, because
measuring the shortcut is the goal.

Model selection is on validation macro-F1. Test data is touched once, at the end.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from src.evaluate.metrics import macro_f1
from src.features.embeddings import (
    DEFAULT_IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    eval_transform,
    pick_device,
)


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Everything that affects a training run, recorded with its results."""

    backbone: str = "resnet18"
    image_size: int = DEFAULT_IMAGE_SIZE
    epochs: int = 5
    batch_size: int = 64
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 6
    label_smoothing: float = 0.0
    seed: int = 0

    def as_dict(self) -> dict[str, object]:
        return {
            "backbone": self.backbone,
            "image_size": self.image_size,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "label_smoothing": self.label_smoothing,
            "seed": self.seed,
        }


def set_seed(seed: int) -> None:
    """Seed every generator the run touches, and record it in the config."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_transform(image_size: int) -> Callable[[Image.Image], torch.Tensor]:
    """Standard light augmentation. See the module docstring for why it is light."""
    composed: Callable[[Image.Image], torch.Tensor] = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0), antialias=True),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return composed


class ImageFolderIndex(Dataset[tuple[torch.Tensor, int]]):
    """Images and integer labels driven by an index frame."""

    def __init__(
        self,
        frame: pd.DataFrame,
        label_to_idx: dict[str, int],
        transform: Callable[[Image.Image], torch.Tensor],
        label_column: str = "label",
    ) -> None:
        self._paths = frame["path"].astype(str).tolist()
        self._labels = [label_to_idx[label] for label in frame[label_column].astype(str)]
        self._transform = transform

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, int]:
        with Image.open(self._paths[position]) as img:
            return self._transform(img.convert("RGB")), self._labels[position]


def build_model(n_classes: int, backbone: str = "resnet18") -> nn.Module:
    if backbone != "resnet18":
        raise ValueError(f"unsupported backbone: {backbone!r}")
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    built: nn.Module = model
    return built


@dataclass
class TrainResult:
    """A trained model plus the per-epoch history that justified its selection."""

    model: nn.Module
    label_to_idx: dict[str, int]
    best_epoch: int
    best_val_macro_f1: float
    history: list[dict[str, float]] = field(default_factory=list)


def finetune(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    labels: Sequence[str],
    config: TrainConfig,
    device: torch.device | None = None,
    progress: Callable[[str], None] | None = None,
) -> TrainResult:
    """Fine-tune end to end, selecting the epoch with the best validation macro-F1.

    Args:
        train_frame, val_frame: index rows with ``path`` and ``label``.
        labels: the full label space, fixing the class index order so that a
            model trained here can be evaluated against another label space
            later by masking logits.
    """
    set_seed(config.seed)
    device = device or pick_device()
    label_to_idx = {label: i for i, label in enumerate(labels)}

    model = build_model(len(labels), config.backbone).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=config.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)

    train_loader = DataLoader(
        ImageFolderIndex(train_frame, label_to_idx, train_transform(config.image_size)),
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        drop_last=False,
        generator=torch.Generator().manual_seed(config.seed),
    )

    best_state: dict[str, torch.Tensor] = {}
    best_score = -1.0
    best_epoch = -1
    history: list[dict[str, float]] = []

    for epoch in range(config.epochs):
        model.train()
        running = 0.0
        seen = 0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), targets)
            loss.backward()
            optimiser.step()
            running += float(loss.item()) * len(targets)
            seen += len(targets)
        scheduler.step()

        val_logits, val_truth = predict(model, val_frame, label_to_idx, config, device)
        val_pred = [labels[i] for i in val_logits.argmax(axis=1)]
        val_true = [labels[i] for i in val_truth]
        score = macro_f1(val_true, val_pred, labels)

        history.append(
            {"epoch": float(epoch), "train_loss": running / max(seen, 1), "val_macro_f1": score}
        )
        if progress:
            progress(
                f"  epoch {epoch + 1}/{config.epochs} "
                f"loss={running / max(seen, 1):.4f} val_macro_f1={score:.4f}"
            )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return TrainResult(
        model=model,
        label_to_idx=label_to_idx,
        best_epoch=best_epoch,
        best_val_macro_f1=best_score,
        history=history,
    )


def predict(
    model: nn.Module,
    frame: pd.DataFrame,
    label_to_idx: dict[str, int],
    config: TrainConfig,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(logits, true class indices)`` for every row of ``frame``."""
    device = device or pick_device()
    model.to(device).eval()

    loader = DataLoader(
        ImageFolderIndex(frame, label_to_idx, eval_transform(config.image_size)),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    logit_chunks: list[np.ndarray] = []
    truth_chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for images, targets in loader:
            logit_chunks.append(model(images.to(device)).float().cpu().numpy())
            truth_chunks.append(targets.numpy())

    return np.concatenate(logit_chunks), np.concatenate(truth_chunks)


def save_model(result: TrainResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": result.model.state_dict(),
            "label_to_idx": result.label_to_idx,
            "best_epoch": result.best_epoch,
            "best_val_macro_f1": result.best_val_macro_f1,
        },
        path,
    )


def load_model(path: Path, backbone: str = "resnet18") -> tuple[nn.Module, dict[str, int]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    label_to_idx: dict[str, int] = payload["label_to_idx"]
    model = build_model(len(label_to_idx), backbone)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, label_to_idx
