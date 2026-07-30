"""Background masking.

If the mask is wrong, experiment 3 is worthless in either direction: leaf pixels
leaking into the background conditions would manufacture the shortcut, and an
over-eager mask would hide it. These tests use synthetic images where the true
mask is known exactly.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data.masking import (
    MIN_PATCH_SIDE,
    background_only,
    background_patch,
    describe_mask,
    leaf_mask,
    select_background_threshold,
)


def _synthetic_pair(
    size: int = 128, leaf_box: tuple[int, int, int, int] = (30, 30, 90, 90)
) -> tuple[np.ndarray, np.ndarray]:
    """A color image with a textured background, and its segmented twin."""
    rng = np.random.default_rng(0)
    color = rng.integers(80, 200, size=(size, size, 3), dtype=np.uint8)
    segmented = np.zeros_like(color)
    top, left, bottom, right = leaf_box
    segmented[top:bottom, left:right] = color[top:bottom, left:right]
    return color, segmented


# ----------------------------------------------------------------- mask recovery


def test_mask_recovers_the_leaf_rectangle() -> None:
    color, segmented = _synthetic_pair()
    mask = leaf_mask(segmented)
    assert mask[40, 40]
    assert not mask[5, 5]
    assert abs(mask.mean() - (60 * 60) / (128 * 128)) < 0.01


def test_mask_tolerates_jpeg_bleed_around_the_edge() -> None:
    """Near-black background pixels must not be mistaken for leaf."""
    _, segmented = _synthetic_pair()
    segmented[:5, :] = 6  # simulated compression bleed, below threshold
    assert not leaf_mask(segmented)[2, 2]


def test_cleanup_fills_dark_lesions_inside_the_leaf() -> None:
    """A near-black lesion is leaf, not background.

    Without hole-filling it would appear as background and leak leaf texture
    into the background-only condition.
    """
    _, segmented = _synthetic_pair()
    segmented[50:56, 50:56] = 0  # dark lesion well inside the leaf

    assert not leaf_mask(segmented, cleanup=False)[52, 52]
    assert leaf_mask(segmented, cleanup=True)[52, 52]


def test_mask_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="expected HxWx3"):
        leaf_mask(np.zeros((8, 8), dtype=np.uint8))


# --------------------------------------------------------------- condition c1


def test_background_only_removes_every_leaf_pixel() -> None:
    color, segmented = _synthetic_pair()
    mask = leaf_mask(segmented)
    out = background_only(color, mask)

    assert (out[mask] == 0).all(), "leaf pixels survived into the background condition"
    assert (out[~mask] == color[~mask]).all(), "background pixels were altered"


def test_background_only_leaves_the_original_untouched() -> None:
    color, segmented = _synthetic_pair()
    before = color.copy()
    background_only(color, leaf_mask(segmented))
    assert (color == before).all()


def test_background_only_rejects_shape_mismatch() -> None:
    color, _ = _synthetic_pair()
    with pytest.raises(ValueError, match="shape mismatch"):
        background_only(color, np.ones((10, 10), dtype=bool))


# --------------------------------------------------------------- condition c2


def test_background_patch_contains_no_leaf() -> None:
    # Leaf small enough that a >=48px leaf-free square exists, as in a real
    # PlantVillage frame where the leaf sits inside a wide plain margin.
    color, segmented = _synthetic_pair(size=256, leaf_box=(80, 80, 176, 176))
    mask = leaf_mask(segmented)
    rng = np.random.default_rng(0)

    patch = background_patch(color, mask, rng)
    assert patch is not None
    assert patch.shape[0] == patch.shape[1] >= MIN_PATCH_SIDE

    # Locate the patch in the source and confirm the mask is empty there.
    matches = [
        (r, c)
        for r in range(color.shape[0] - patch.shape[0] + 1)
        for c in range(color.shape[1] - patch.shape[1] + 1)
        if np.array_equal(color[r : r + patch.shape[0], c : c + patch.shape[1]], patch)
    ]
    assert matches
    assert any(not mask[r : r + patch.shape[0], c : c + patch.shape[1]].any() for r, c in matches)


def test_background_patch_returns_none_when_the_leaf_fills_the_frame() -> None:
    """No usable patch must be reported as such, not silently downsized."""
    color, segmented = _synthetic_pair(size=64, leaf_box=(2, 2, 62, 62))
    mask = leaf_mask(segmented)
    assert background_patch(color, mask, np.random.default_rng(0)) is None


def test_background_patch_position_varies_with_the_seed() -> None:
    """Always taking the top-left corner would bias every image identically."""
    color, segmented = _synthetic_pair(size=256, leaf_box=(100, 100, 150, 150))
    mask = leaf_mask(segmented)
    patches = [
        background_patch(color, mask, np.random.default_rng(seed)) for seed in range(6)
    ]
    assert all(p is not None for p in patches)
    assert len({p.tobytes() for p in patches if p is not None}) > 1


# ------------------------------------------------------------------- reporting


def test_describe_mask_flags_degenerate_masks() -> None:
    _, all_background = _synthetic_pair(size=64, leaf_box=(0, 0, 1, 1))
    assert describe_mask(leaf_mask(all_background)).degenerate

    _, mostly_leaf = _synthetic_pair(size=64, leaf_box=(0, 0, 64, 64))
    assert describe_mask(leaf_mask(mostly_leaf)).degenerate

    _, normal = _synthetic_pair()
    info = describe_mask(leaf_mask(normal))
    assert not info.degenerate
    assert info.usable_for_background_only
    assert 0.1 < info.leaf_fraction < 0.4


def test_threshold_selection_runs_on_given_images_only(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The threshold is chosen from validation images and the choice is auditable."""
    from PIL import Image

    paths = []
    for i in range(3):
        _, segmented = _synthetic_pair(leaf_box=(20 + i, 20, 90, 90))
        path = tmp_path / f"seg{i}.png"
        Image.fromarray(segmented).save(path)
        paths.append(path)

    chosen, diagnostics = select_background_threshold(paths)
    assert chosen in diagnostics
    assert set(diagnostics[chosen]) == {
        "degenerate_fraction",
        "median_leaf_fraction",
        "mean_leaf_fraction",
    }
    assert diagnostics[chosen]["degenerate_fraction"] == 0.0


def test_threshold_selection_needs_images() -> None:
    with pytest.raises(ValueError, match="at least one validation image"):
        select_background_threshold([])
