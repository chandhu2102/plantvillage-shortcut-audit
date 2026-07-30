"""Load and validate the PlantDoc -> PlantVillage label alignment.

The alignment is the single decision the cross-domain result rests on, so it
lives in ``configs/label_map.yaml`` as data and is validated on load rather than
being scattered through the pipeline as dictionary literals.

Two label spaces come out of it:

``SHARED_27``
    Every aligned class, including the three whose mapping is an assumption
    forced by a coarser PlantDoc name. This is the headline space.
``SHARED_24``
    Confident mappings only. Reported alongside SHARED-27 as a sensitivity
    check: the gap between the two *is* the uncertainty that label alignment
    introduces, and it bounds how far the cross-domain number can be trusted.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal

import yaml

from src.data.constants import PLANTDOC_CLASSES, PLANTVILLAGE_CLASSES

DEFAULT_LABEL_MAP: Final[Path] = Path(__file__).resolve().parents[2] / "configs" / "label_map.yaml"


class Confidence(StrEnum):
    """How much weight the alignment of one class pair can bear."""

    CONFIDENT = "confident"
    APPROXIMATE = "approximate"
    EXCLUDED = "excluded"


LabelSpace = Literal["shared_27", "shared_24"]

#: Which confidence levels each label space admits.
_SPACE_MEMBERS: Final[dict[LabelSpace, frozenset[Confidence]]] = {
    "shared_27": frozenset({Confidence.CONFIDENT, Confidence.APPROXIMATE}),
    "shared_24": frozenset({Confidence.CONFIDENT}),
}


@dataclass(frozen=True, slots=True)
class ClassMapping:
    """One PlantDoc class and the PlantVillage class it is aligned to."""

    plantdoc: str
    plantvillage: str
    confidence: Confidence
    note: str

    @property
    def is_approximate(self) -> bool:
        return self.confidence is Confidence.APPROXIMATE


class LabelMapError(ValueError):
    """The label map is internally inconsistent or disagrees with the datasets."""


@dataclass(frozen=True, slots=True)
class LabelMap:
    """The validated alignment plus the label spaces derived from it."""

    mappings: tuple[ClassMapping, ...]
    plantvillage_unmapped: tuple[str, ...]

    # ---------------------------------------------------------------- lookups

    def classes_in(self, space: LabelSpace) -> tuple[str, ...]:
        """PlantVillage class names forming ``space``, in canonical order.

        Canonical order is ``PLANTVILLAGE_CLASSES`` order, not YAML order, so
        that confusion-matrix axes are stable across runs and label spaces.
        """
        admitted = _SPACE_MEMBERS[space]
        members = {m.plantvillage for m in self.mappings if m.confidence in admitted}
        return tuple(c for c in PLANTVILLAGE_CLASSES if c in members)

    def plantdoc_to_pv(self, space: LabelSpace) -> dict[str, str]:
        """PlantDoc directory name -> PlantVillage class, restricted to ``space``."""
        admitted = _SPACE_MEMBERS[space]
        return {m.plantdoc: m.plantvillage for m in self.mappings if m.confidence in admitted}

    def approximate_classes(self) -> tuple[str, ...]:
        """PlantVillage classes reached by an approximate mapping.

        Every results table flags these; they are the ones SHARED-24 drops.
        """
        return tuple(m.plantvillage for m in self.mappings if m.is_approximate)

    def excluded(self) -> tuple[ClassMapping, ...]:
        return tuple(m for m in self.mappings if m.confidence is Confidence.EXCLUDED)

    def note_for(self, plantdoc_class: str) -> str:
        for m in self.mappings:
            if m.plantdoc == plantdoc_class:
                return m.note
        raise KeyError(plantdoc_class)


def load_label_map(path: Path | str = DEFAULT_LABEL_MAP) -> LabelMap:
    """Read, validate and return the label map.

    Validation is deliberately strict: a silently wrong alignment would corrupt
    every cross-domain number without failing anything.

    Raises:
        LabelMapError: on unknown class names, duplicates, a non-injective
            mapping, or a ``plantvillage_unmapped`` list that disagrees with the
            mappings themselves.
    """
    raw = _read_yaml(Path(path))
    mappings = _parse_mappings(raw)
    unmapped = tuple(_require_list(raw, "plantvillage_unmapped"))

    _validate_names(mappings, unmapped)
    _validate_injective(mappings)
    _validate_partition(mappings, unmapped)

    label_map = LabelMap(mappings=mappings, plantvillage_unmapped=unmapped)
    _validate_space_sizes(label_map)
    return label_map


# --------------------------------------------------------------------- parsing


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise LabelMapError(f"{path}: expected a mapping at the top level")
    return raw


def _require_list(raw: dict[str, Any], key: str) -> list[str]:
    value = raw.get(key)
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise LabelMapError(f"'{key}' must be a list of strings")
    return value


def _parse_mappings(raw: dict[str, Any]) -> tuple[ClassMapping, ...]:
    entries = raw.get("mappings")
    if not isinstance(entries, list):
        raise LabelMapError("'mappings' must be a list")

    parsed: list[ClassMapping] = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise LabelMapError(f"mappings[{i}]: expected a mapping")
        try:
            confidence = Confidence(entry["confidence"])
        except KeyError as exc:
            raise LabelMapError(f"mappings[{i}]: missing 'confidence'") from exc
        except ValueError as exc:
            raise LabelMapError(
                f"mappings[{i}]: confidence must be one of {[c.value for c in Confidence]}"
            ) from exc
        try:
            parsed.append(
                ClassMapping(
                    plantdoc=str(entry["plantdoc"]),
                    plantvillage=str(entry["plantvillage"]),
                    confidence=confidence,
                    note=str(entry.get("note", "")).strip(),
                )
            )
        except KeyError as exc:
            raise LabelMapError(f"mappings[{i}]: missing {exc}") from exc
    return tuple(parsed)


# ------------------------------------------------------------------ validation


def _validate_names(mappings: tuple[ClassMapping, ...], unmapped: tuple[str, ...]) -> None:
    pv_known = set(PLANTVILLAGE_CLASSES)
    pd_known = set(PLANTDOC_CLASSES)

    for m in mappings:
        if m.plantdoc not in pd_known:
            raise LabelMapError(f"unknown PlantDoc class: {m.plantdoc!r}")
        if m.plantvillage not in pv_known:
            raise LabelMapError(f"unknown PlantVillage class: {m.plantvillage!r}")

    covered_pd = [m.plantdoc for m in mappings]
    if len(covered_pd) != len(set(covered_pd)):
        raise LabelMapError("a PlantDoc class appears more than once in 'mappings'")
    missing_pd = pd_known - set(covered_pd)
    if missing_pd:
        raise LabelMapError(f"PlantDoc classes absent from the map: {sorted(missing_pd)}")

    for name in unmapped:
        if name not in pv_known:
            raise LabelMapError(f"unknown PlantVillage class in 'plantvillage_unmapped': {name!r}")
    if len(set(unmapped)) != len(unmapped):
        raise LabelMapError("'plantvillage_unmapped' contains duplicates")


def _validate_injective(mappings: tuple[ClassMapping, ...]) -> None:
    """No two PlantDoc classes may target the same PlantVillage class.

    A many-to-one map would make the shared label space ambiguous and quietly
    merge two field classes into one lab class.
    """
    targets = [m.plantvillage for m in mappings]
    duplicated = sorted({t for t in targets if targets.count(t) > 1})
    if duplicated:
        raise LabelMapError(f"mapping is not injective; shared targets: {duplicated}")


def _validate_partition(mappings: tuple[ClassMapping, ...], unmapped: tuple[str, ...]) -> None:
    """Mapped targets and the unmapped list must partition the 38 PV classes."""
    mapped = {m.plantvillage for m in mappings}
    overlap = mapped & set(unmapped)
    if overlap:
        raise LabelMapError(f"classes listed as unmapped but also mapped: {sorted(overlap)}")
    missing = set(PLANTVILLAGE_CLASSES) - mapped - set(unmapped)
    if missing:
        raise LabelMapError(
            f"PlantVillage classes neither mapped nor listed as unmapped: {sorted(missing)}"
        )


def _validate_space_sizes(label_map: LabelMap) -> None:
    """Guard the names: SHARED-27 and SHARED-24 must actually hold 27 and 24."""
    for space, expected in (("shared_27", 27), ("shared_24", 24)):
        actual = len(label_map.classes_in(space))  # type: ignore[arg-type]
        if actual != expected:
            raise LabelMapError(f"{space} holds {actual} classes, expected {expected}")
