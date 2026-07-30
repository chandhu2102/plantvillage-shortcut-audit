"""Experiment configuration: one YAML per variant, validated on load.

Every config inherits ``configs/base.yaml`` unless it opts out, so the shared
methodology — three seeds, the same backbone, the same image size — is stated
once and cannot drift between experiments by accident.

The resolved config is written next to the results it produced, together with a
hash, so any number in ``results/`` can be traced back to exactly what produced
it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import yaml

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
CONFIG_DIR: Final[Path] = REPO_ROOT / "configs"
BASE_CONFIG: Final[Path] = CONFIG_DIR / "base.yaml"
RESULTS_DIR: Final[Path] = REPO_ROOT / "results"

KNOWN_EXPERIMENTS: Final[frozenset[str]] = frozenset(
    {"supervised", "dedup_audit", "crossdomain", "fieldcurve", "gradcam"}
)


class ConfigError(ValueError):
    """The config is missing something, or asks for something that does not exist."""


@dataclass(frozen=True, slots=True)
class Config:
    """A resolved experiment configuration."""

    name: str
    experiment: str
    raw: dict[str, Any] = field(repr=False)

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    def require(self, key: str) -> Any:
        if key not in self.raw:
            raise ConfigError(f"{self.name}: missing required key {key!r}")
        return self.raw[key]

    @property
    def seeds(self) -> list[int]:
        return [int(s) for s in self.raw.get("seeds", [0, 1, 2])]

    @property
    def results_dir(self) -> Path:
        return RESULTS_DIR / self.name

    @property
    def hash(self) -> str:
        payload = json.dumps(self.raw, sort_keys=True, default=str).encode()
        return hashlib.sha256(payload).hexdigest()[:12]

    def write_provenance(self) -> None:
        """Record the exact config beside its results."""
        self.results_dir.mkdir(parents=True, exist_ok=True)
        (self.results_dir / "config.resolved.json").write_text(
            json.dumps({"name": self.name, "hash": self.hash, "config": self.raw}, indent=2)
            + "\n",
            encoding="utf-8",
        )


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict merge; ``override`` wins at every level."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: Path | str) -> Config:
    """Read a config, merge it onto the base, and validate it.

    Raises:
        ConfigError: on a missing file, an unknown ``experiment`` value, or a
            missing ``name``.
    """
    config_path = Path(path)
    if not config_path.exists():
        candidate = CONFIG_DIR / config_path.name
        if not candidate.exists():
            raise ConfigError(f"no such config: {path}")
        config_path = candidate

    with config_path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{config_path}: expected a mapping at the top level")

    if raw.pop("inherit_base", True) and config_path.resolve() != BASE_CONFIG.resolve():
        with BASE_CONFIG.open(encoding="utf-8") as fh:
            base = yaml.safe_load(fh) or {}
        raw = _deep_merge(base, raw)

    name = raw.get("name") or config_path.stem
    experiment = raw.get("experiment")
    if experiment not in KNOWN_EXPERIMENTS:
        raise ConfigError(
            f"{name}: experiment must be one of {sorted(KNOWN_EXPERIMENTS)}, got {experiment!r}"
        )

    return Config(name=str(name), experiment=str(experiment), raw=raw)
