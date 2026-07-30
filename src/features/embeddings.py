"""Cache penultimate-layer features from a frozen ImageNet backbone.

Two consumers, one cache:

* deduplication, where cosine similarity between embeddings catches the
  near-duplicates that perceptual hashing misses (re-crops, exposure changes);
* the linear probes used for the field-data curve and the cheap sensitivity
  checks.

Embeddings are keyed by ``image_id`` and by a fingerprint of how they were
produced, so a change of backbone or transform invalidates the cache instead of
silently mixing two feature spaces.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

DEFAULT_BACKBONE: Final[str] = "resnet18"
DEFAULT_IMAGE_SIZE: Final[int] = 224
IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)


def pick_device() -> torch.device:
    """MPS on this Mac, CUDA if it ever runs elsewhere, CPU as the fallback."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_backbone(name: str = DEFAULT_BACKBONE) -> tuple[nn.Module, int]:
    """Return ``(feature extractor, feature dimension)`` with the head removed."""
    if name != "resnet18":
        raise ValueError(f"unsupported backbone: {name!r}")
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    dim = model.fc.in_features
    model.fc = nn.Identity()
    model.eval()
    return model, dim


def eval_transform(image_size: int = DEFAULT_IMAGE_SIZE) -> Callable[[Image.Image], torch.Tensor]:
    """Deterministic resize/normalise used for embedding and for evaluation."""
    composed: Callable[[Image.Image], torch.Tensor] = transforms.Compose(
        [
            transforms.Resize(image_size, antialias=True),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return composed


class _PathDataset(Dataset[torch.Tensor]):
    """Load images from paths with a fixed transform."""

    def __init__(
        self, paths: Sequence[str], transform: Callable[[Image.Image], torch.Tensor]
    ) -> None:
        self._paths = list(paths)
        self._transform = transform

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, position: int) -> torch.Tensor:
        with Image.open(self._paths[position]) as img:
            return self._transform(img.convert("RGB"))


@dataclass(frozen=True, slots=True)
class EmbeddingCache:
    """Embeddings plus the ids they belong to."""

    image_ids: tuple[str, ...]
    vectors: np.ndarray  # (n, dim) float32
    fingerprint: str

    def __post_init__(self) -> None:
        if len(self.image_ids) != len(self.vectors):
            raise ValueError(
                f"{len(self.image_ids)} ids but {len(self.vectors)} vectors"
            )

    def normalised(self) -> np.ndarray:
        """L2-normalised copy, so a dot product is a cosine similarity."""
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        unit: np.ndarray = (self.vectors / np.maximum(norms, 1e-12)).astype(np.float32)
        return unit

    def subset(self, image_ids: Sequence[str]) -> EmbeddingCache:
        position = {image_id: i for i, image_id in enumerate(self.image_ids)}
        missing = [i for i in image_ids if i not in position]
        if missing:
            raise KeyError(f"{len(missing)} ids absent from the cache, e.g. {missing[:3]}")
        rows = [position[i] for i in image_ids]
        return EmbeddingCache(tuple(image_ids), self.vectors[rows], self.fingerprint)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        (directory / "meta.json").write_text(
            json.dumps({"image_ids": list(self.image_ids), "fingerprint": self.fingerprint}),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> EmbeddingCache:
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        vectors = np.load(directory / "vectors.npy")
        return cls(tuple(meta["image_ids"]), vectors, meta["fingerprint"])


def fingerprint(backbone: str, image_size: int, column: str) -> str:
    """Identify a feature space so an incompatible cache is never reused."""
    payload = f"{backbone}|{image_size}|{column}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def embed_index(
    index: pd.DataFrame,
    cache_dir: Path,
    column: str = "path",
    backbone: str = DEFAULT_BACKBONE,
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = 128,
    num_workers: int = 6,
    device: torch.device | None = None,
) -> EmbeddingCache:
    """Embed every row of ``index``, reusing ``cache_dir`` when it matches.

    Args:
        index: image index with ``image_id`` and the image path in ``column``.
        cache_dir: directory holding ``vectors.npy`` and ``meta.json``.
        column: which path column to embed — ``path`` for color, or
            ``path_segmented`` for the background-removed variant.

    Returns:
        The cache, loaded from disk when the fingerprint and the id list both
        match and recomputed otherwise.
    """
    want = fingerprint(backbone, image_size, column)
    image_ids = tuple(index["image_id"].astype(str))

    if (cache_dir / "meta.json").exists():
        cached = EmbeddingCache.load(cache_dir)
        if cached.fingerprint == want and cached.image_ids == image_ids:
            return cached

    model, _ = load_backbone(backbone)
    device = device or pick_device()
    model.to(device)

    loader = DataLoader(
        _PathDataset(index[column].astype(str).tolist(), eval_transform(image_size)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            features = model(batch.to(device, non_blocking=True))
            chunks.append(features.float().cpu().numpy())

    cache = EmbeddingCache(image_ids, np.concatenate(chunks).astype(np.float32), want)
    cache.save(cache_dir)
    return cache
