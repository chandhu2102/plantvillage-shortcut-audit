"""The label alignment is the assumption every cross-domain number inherits.

These tests pin it down: that it is injective, that it covers both datasets
exactly, that the two reported label spaces are what their names claim, and that
the approximate mappings are exactly the three we documented — so that a future
edit widening the "confident" set has to be deliberate.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import yaml

from src.data.constants import PLANTDOC_CLASSES, PLANTVILLAGE_CLASSES
from src.data.labels import Confidence, LabelMapError, load_label_map

# The three mappings that are assumptions rather than identities, and the one
# unusable class. Spelled out here so widening either set fails a test.
EXPECTED_APPROXIMATE = {
    "Pepper,_bell___Bacterial_spot",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Strawberry___healthy",
}
EXPECTED_EXCLUDED = {"Tomato___Spider_mites Two-spotted_spider_mite"}
EXPECTED_UNMAPPED = {
    "Apple___Black_rot",
    "Cherry_(including_sour)___Powdery_mildew",
    "Corn_(maize)___healthy",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Potato___healthy",
    "Strawberry___Leaf_scorch",
    "Tomato___Target_Spot",
}


@pytest.fixture(scope="module")
def label_map():  # type: ignore[no-untyped-def]
    return load_label_map()


# ------------------------------------------------------------------- coverage


def test_every_plantdoc_class_is_mapped(label_map) -> None:  # type: ignore[no-untyped-def]
    assert {m.plantdoc for m in label_map.mappings} == set(PLANTDOC_CLASSES)


def test_mapped_and_unmapped_partition_plantvillage(label_map) -> None:  # type: ignore[no-untyped-def]
    mapped = {m.plantvillage for m in label_map.mappings}
    assert mapped.isdisjoint(label_map.plantvillage_unmapped)
    assert mapped | set(label_map.plantvillage_unmapped) == set(PLANTVILLAGE_CLASSES)


def test_unmapped_set_is_exactly_as_documented(label_map) -> None:  # type: ignore[no-untyped-def]
    assert set(label_map.plantvillage_unmapped) == EXPECTED_UNMAPPED


def test_mapping_is_injective(label_map) -> None:  # type: ignore[no-untyped-def]
    targets = [m.plantvillage for m in label_map.mappings]
    assert len(targets) == len(set(targets))


# --------------------------------------------------------------- label spaces


def test_shared_spaces_have_the_sizes_their_names_claim(label_map) -> None:  # type: ignore[no-untyped-def]
    assert len(label_map.classes_in("shared_27")) == 27
    assert len(label_map.classes_in("shared_24")) == 24


def test_shared_24_is_shared_27_minus_the_approximate_classes(label_map) -> None:  # type: ignore[no-untyped-def]
    s27 = set(label_map.classes_in("shared_27"))
    s24 = set(label_map.classes_in("shared_24"))
    assert s24 < s27
    assert s27 - s24 == EXPECTED_APPROXIMATE


def test_approximate_and_excluded_sets_are_pinned(label_map) -> None:  # type: ignore[no-untyped-def]
    assert set(label_map.approximate_classes()) == EXPECTED_APPROXIMATE
    assert {m.plantvillage for m in label_map.excluded()} == EXPECTED_EXCLUDED


def test_excluded_class_is_in_neither_space(label_map) -> None:  # type: ignore[no-untyped-def]
    for space in ("shared_27", "shared_24"):
        assert EXPECTED_EXCLUDED.isdisjoint(label_map.classes_in(space))


def test_classes_are_returned_in_canonical_plantvillage_order(label_map) -> None:  # type: ignore[no-untyped-def]
    """Confusion-matrix axes must not depend on YAML ordering."""
    for space in ("shared_27", "shared_24"):
        returned = label_map.classes_in(space)
        assert list(returned) == [c for c in PLANTVILLAGE_CLASSES if c in set(returned)]


def test_plantdoc_to_pv_lookup_matches_the_space(label_map) -> None:  # type: ignore[no-untyped-def]
    lookup = label_map.plantdoc_to_pv("shared_27")
    assert len(lookup) == 27
    assert set(lookup.values()) == set(label_map.classes_in("shared_27"))
    assert "Tomato two spotted spider mites leaf" not in lookup


def test_approximate_mappings_carry_a_written_justification(label_map) -> None:  # type: ignore[no-untyped-def]
    """An approximate mapping without a stated reason cannot be audited."""
    for m in label_map.mappings:
        if m.confidence is not Confidence.CONFIDENT:
            assert len(m.note) > 40, f"{m.plantdoc} needs a justification note"


# ------------------------------------------------------- validation behaviour


def _write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "label_map.yaml"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


def test_rejects_unknown_plantdoc_class(tmp_path: Path, label_map) -> None:  # type: ignore[no-untyped-def]
    doc = _as_dict(label_map)
    doc["mappings"][0]["plantdoc"] = "Definitely Not A Class"
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(LabelMapError, match="unknown PlantDoc class"):
        load_label_map(path)


def test_rejects_non_injective_mapping(tmp_path: Path, label_map) -> None:  # type: ignore[no-untyped-def]
    doc = _as_dict(label_map)
    doc["mappings"][1]["plantvillage"] = doc["mappings"][0]["plantvillage"]
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(LabelMapError, match="not injective"):
        load_label_map(path)


def test_rejects_incomplete_partition(tmp_path: Path, label_map) -> None:  # type: ignore[no-untyped-def]
    doc = _as_dict(label_map)
    doc["plantvillage_unmapped"].pop()
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(LabelMapError, match="neither mapped nor listed"):
        load_label_map(path)


def test_rejects_bad_confidence_value(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """
        mappings:
          - plantdoc: "Apple leaf"
            plantvillage: "Apple___healthy"
            confidence: probably
        plantvillage_unmapped: []
        """,
    )
    with pytest.raises(LabelMapError, match="confidence must be one of"):
        load_label_map(path)


def _as_dict(label_map) -> dict:  # type: ignore[no-untyped-def, type-arg]
    """Round-trip the loaded map back to raw YAML structure for mutation tests."""
    return {
        "mappings": [
            {
                "plantdoc": m.plantdoc,
                "plantvillage": m.plantvillage,
                "confidence": m.confidence.value,
                "note": m.note,
            }
            for m in label_map.mappings
        ],
        "plantvillage_unmapped": list(label_map.plantvillage_unmapped),
    }
