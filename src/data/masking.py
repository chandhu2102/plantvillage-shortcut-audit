"""Derive the background-shortcut conditions from the segmented variant.

PlantVillage does not ship masks, it ships a *segmented* copy of every image
with the background painted black. Thresholding that copy recovers the mask, and
the mask gives us the two ablation conditions:

``background_only`` (condition c1)
    The color image with every leaf pixel zeroed. What survives is the
    background *and the leaf's silhouette*.
``background_patch`` (condition c2)
    A square crop taken entirely from outside the leaf. No silhouette survives.

Both conditions exist because they answer different questions. If c1 scores well
that could mean "the background carries the class" or merely "the outline of the
leaf identifies the crop, and the crop narrows the class list to two or three."
c2 removes the second explanation. Reporting only c1 would overstate the
background effect, so both are reported.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from PIL import Image
from scipy import ndimage

#: A segmented pixel counts as background when all channels fall at or below
#: this value. Not zero: JPEG compression bleeds the black background up to
#: single-digit values around the leaf edge. Selected on the validation split
#: (see ``select_background_threshold``), never on test.
DEFAULT_BACKGROUND_THRESHOLD: Final[int] = 12

#: Masks outside this band are unusable: essentially all leaf (nothing left to
#: call background) or essentially all background (segmentation failed).
MIN_LEAF_FRACTION: Final[float] = 0.02
MAX_LEAF_FRACTION: Final[float] = 0.98

#: Smallest acceptable side for a background patch, in pixels of the source
#: image. Below this the patch is mostly upsampling artefact.
MIN_PATCH_SIDE: Final[int] = 48


@dataclass(frozen=True, slots=True)
class MaskInfo:
    """What the mask looks like for one image, for the reported distribution."""

    leaf_fraction: float
    degenerate: bool
    patch_side: int  # 0 when no all-background patch of usable size exists

    @property
    def usable_for_background_only(self) -> bool:
        return not self.degenerate

    @property
    def usable_for_background_patch(self) -> bool:
        return not self.degenerate and self.patch_side >= MIN_PATCH_SIDE


def load_rgb(path: Path | str) -> np.ndarray:
    """Read an image as uint8 HxWx3."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def leaf_mask(
    segmented: np.ndarray,
    threshold: int = DEFAULT_BACKGROUND_THRESHOLD,
    cleanup: bool = True,
) -> np.ndarray:
    """Boolean mask, True where the segmented image kept the leaf.

    Args:
        segmented: HxWx3 uint8 from the segmented variant.
        threshold: a pixel is background when every channel is <= this.
        cleanup: run a binary opening then closing to drop speckle and fill
            pinholes. Dark lesions on the leaf can sit near black and would
            otherwise punch holes in the leaf that leak leaf texture into the
            "background" conditions — exactly the contamination the ablation
            must avoid.

    Returns:
        HxW boolean array.
    """
    if segmented.ndim != 3 or segmented.shape[2] != 3:
        raise ValueError(f"expected HxWx3, got {segmented.shape}")

    mask = (segmented > threshold).any(axis=2)
    if cleanup:
        structure = np.ones((3, 3), dtype=bool)
        # Opening treats outside-the-frame as background (the default), which is
        # correct. Closing must treat it as foreground: with the default the
        # erosion half of the close eats a 2px border off any leaf that reaches
        # the frame edge, which would push leaf pixels into the background
        # conditions.
        mask = ndimage.binary_opening(mask, structure=structure, iterations=1)
        mask = ndimage.binary_closing(mask, structure=structure, iterations=2, border_value=1)
        mask = ndimage.binary_fill_holes(mask)
    return np.asarray(mask, dtype=bool)


def describe_mask(mask: np.ndarray, rng: np.random.Generator | None = None) -> MaskInfo:
    """Leaf area and largest usable background patch for one mask."""
    fraction = float(mask.mean())
    degenerate = not (MIN_LEAF_FRACTION <= fraction <= MAX_LEAF_FRACTION)
    side = 0 if degenerate else _largest_background_patch(mask, rng)[0]
    return MaskInfo(leaf_fraction=fraction, degenerate=degenerate, patch_side=side)


def background_only(color: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Condition c1: the color image with the leaf region zeroed.

    The hole is filled with black rather than with a plausible texture. Filling
    it with, say, the background's mean colour would hide the silhouette, but it
    would also fabricate pixels; c2 is the honest way to remove the silhouette,
    so c1 keeps the hole visible and is reported as "background + silhouette".
    """
    if color.shape[:2] != mask.shape:
        raise ValueError(f"shape mismatch: image {color.shape[:2]} vs mask {mask.shape}")
    out = color.copy()
    out[mask] = 0
    return out


def background_patch(
    color: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray | None:
    """Condition c2: a square crop containing no leaf pixels at all.

    Returns:
        The crop, or None when the leaf leaves no square of at least
        ``MIN_PATCH_SIDE`` free. Callers must drop those images from c2 and
        report how many were dropped — silently substituting a smaller or
        partially-leaf patch would contaminate the condition.
    """
    side, top, left = _largest_background_patch(mask, rng)
    if side < MIN_PATCH_SIDE:
        return None
    return color[top : top + side, left : left + side].copy()


def _largest_background_patch(
    mask: np.ndarray, rng: np.random.Generator | None = None
) -> tuple[int, int, int]:
    """Find a big leaf-free square: ``(side, top, left)``, side 0 if none.

    Binary-searches the side length over an integral image of the mask, so the
    cost is O(HW log min(H, W)) rather than trying every window size. Among the
    valid positions for the winning size one is chosen at random (seeded) rather
    than always taking the top-left corner, which would bias every image's patch
    towards the same region of the frame.
    """
    height, width = mask.shape
    integral = np.zeros((height + 1, width + 1), dtype=np.int32)
    integral[1:, 1:] = np.cumsum(np.cumsum(mask.astype(np.int32), axis=0), axis=1)

    def positions(side: int) -> tuple[np.ndarray, np.ndarray]:
        """Top-left corners where a ``side``x``side`` window holds no leaf."""
        if side > height or side > width:
            return np.array([], dtype=int), np.array([], dtype=int)
        window = (
            integral[side:, side:]
            - integral[:-side, side:]
            - integral[side:, :-side]
            + integral[:-side, :-side]
        )
        return np.nonzero(window == 0)

    low, high, best = MIN_PATCH_SIDE, min(height, width), 0
    while low <= high:
        mid = (low + high) // 2
        if len(positions(mid)[0]):
            best, low = mid, mid + 1
        else:
            high = mid - 1

    if best == 0:
        return 0, 0, 0
    tops, lefts = positions(best)
    choice = 0 if rng is None else int(rng.integers(len(tops)))
    return best, int(tops[choice]), int(lefts[choice])


def select_background_threshold(
    segmented_paths: list[Path],
    candidates: tuple[int, ...] = (0, 4, 8, 12, 16, 24, 32),
) -> tuple[int, dict[int, dict[str, float]]]:
    """Choose the background threshold on validation images only.

    The criterion is not accuracy of anything downstream — it is mask sanity:
    minimise the fraction of images whose mask is degenerate, breaking ties
    towards the threshold whose median leaf fraction is closest to the median
    across all candidates. That keeps the choice independent of any model and
    of the test split.

    Returns:
        ``(chosen threshold, per-threshold diagnostics)``. The diagnostics go
        into results/ so the choice is auditable.
    """
    if not segmented_paths:
        raise ValueError("need at least one validation image to select a threshold")

    diagnostics: dict[int, dict[str, float]] = {}
    fractions_by_threshold: dict[int, list[float]] = {}

    for threshold in candidates:
        fractions = [
            float(leaf_mask(load_rgb(path), threshold=threshold).mean()) for path in segmented_paths
        ]
        fractions_by_threshold[threshold] = fractions
        array = np.asarray(fractions)
        degenerate = float(((array < MIN_LEAF_FRACTION) | (array > MAX_LEAF_FRACTION)).mean())
        diagnostics[threshold] = {
            "degenerate_fraction": degenerate,
            "median_leaf_fraction": float(np.median(array)),
            "mean_leaf_fraction": float(array.mean()),
        }

    overall_median = float(
        np.median([d["median_leaf_fraction"] for d in diagnostics.values()])
    )
    chosen = min(
        candidates,
        key=lambda t: (
            diagnostics[t]["degenerate_fraction"],
            abs(diagnostics[t]["median_leaf_fraction"] - overall_median),
        ),
    )
    return chosen, diagnostics
