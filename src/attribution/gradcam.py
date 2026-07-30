"""Grad-CAM, implemented directly so the attribution has no hidden behaviour.

Standard Grad-CAM: weight each channel of a convolutional feature map by the
mean gradient of the target logit with respect to that channel, sum, ReLU,
upsample. Deliberately not Grad-CAM++ or anything smoothed — a plain method with
no tunable knobs is harder to accidentally tune towards the story.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as functional_ops


@dataclass
class GradCAM:
    """Attribution maps from one convolutional layer of a model."""

    model: nn.Module
    target_layer: nn.Module

    def __post_init__(self) -> None:
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles = [
            self.target_layer.register_forward_hook(self._save_activations),
            self.target_layer.register_full_backward_hook(self._save_gradients),
        ]

    # ------------------------------------------------------------------ hooks

    def _save_activations(self, _module: nn.Module, _inputs: Any, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradients(
        self, _module: nn.Module, _grad_input: Any, grad_output: tuple[torch.Tensor, ...]
    ) -> None:
        self._gradients = grad_output[0].detach()

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()

    def __enter__(self) -> GradCAM:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------- main

    def __call__(self, images: torch.Tensor, class_indices: torch.Tensor) -> np.ndarray:
        """Attribution maps for a batch, normalised to [0, 1] per image.

        Args:
            images: ``(n, 3, H, W)`` preprocessed batch.
            class_indices: ``(n,)`` logit index to explain per image. Pass the
                *predicted* class to see what drove the answer, or the *true*
                class to see what evidence the model failed to use.

        Returns:
            ``(n, H, W)`` float array.
        """
        self.model.zero_grad(set_to_none=True)
        was_training = self.model.training
        self.model.eval()

        images = images.clone().requires_grad_(True)
        logits = self.model(images)
        selected = logits.gather(1, class_indices.view(-1, 1)).sum()
        selected.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("no activations captured; is target_layer part of this model?")

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = functional_ops.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = functional_ops.interpolate(
            cam, size=images.shape[-2:], mode="bilinear", align_corners=False
        )
        cam = cam.squeeze(1)

        flattened = cam.flatten(1)
        lowest = flattened.min(dim=1, keepdim=True).values
        highest = flattened.max(dim=1, keepdim=True).values
        normalised = (flattened - lowest) / (highest - lowest).clamp_min(1e-8)

        if was_training:
            self.model.train()
        return normalised.view_as(cam).cpu().numpy()


def resolve_layer(model: nn.Module, name: str) -> nn.Module:
    """Look up a layer by dotted name, e.g. ``layer4`` or ``layer4.1.conv2``."""
    module: nn.Module = model
    for part in name.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)  # type: ignore[index]
    return module


def overlay(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a heat map over an RGB image, returning uint8 HxWx3."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import colormaps

    heat = colormaps["inferno"](cam)[..., :3]
    blended = (1 - alpha) * (image.astype(np.float32) / 255.0) + alpha * heat
    blended_uint8: np.ndarray = (np.clip(blended, 0, 1) * 255).astype(np.uint8)
    return blended_uint8
