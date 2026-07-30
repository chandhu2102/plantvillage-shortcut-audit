#!/usr/bin/env python3
"""Fetch the datasets. Images are gitignored; the manifest is not.

PlantVillage is fetched with a partial clone plus sparse checkout so that the
unused ``grayscale`` variant (a third of a 2.1 GB repository) is never
downloaded. PlantDoc is small enough to clone whole.

Everything lands under ``data/``:

    data/plantvillage/raw/color/<class>/<uuid>___<code> <n>.JPG
    data/plantvillage/raw/segmented/<class>/<uuid>___<code> <n>_final_masked.jpg
    data/plantvillage/leaf-map.json
    data/plantdoc/{train,test}/<class>/<file>
    data/MANIFEST.json              <- committed; pins the snapshot

The manifest records the resolved git commit of each source plus a per-class
file count and a SHA-256 over the sorted file list, so a later run can prove it
is looking at the same snapshot the reported numbers came from.

Usage:
    python scripts/fetch_data.py                 # fetch anything missing
    python scripts/fetch_data.py --verify-only   # re-check an existing download
    python scripts/fetch_data.py --force         # re-clone from scratch
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.constants import (  # noqa: E402
    EXPECTED_PLANTDOC_IMAGES,
    EXPECTED_PLANTVILLAGE_COLOR_IMAGES,
    EXPECTED_PLANTVILLAGE_SEGMENTED_IMAGES,
    PLANTDOC_CLASSES,
    PLANTVILLAGE_CLASSES,
    SEGMENTED_ONLY_ORPHAN,
)
from src.data.index import join_key, source_key  # noqa: E402

DATA_DIR: Final[Path] = REPO_ROOT / "data"
PV_DIR: Final[Path] = DATA_DIR / "plantvillage"
PD_DIR: Final[Path] = DATA_DIR / "plantdoc"
MANIFEST: Final[Path] = DATA_DIR / "MANIFEST.json"

PV_REPO: Final[str] = "https://github.com/spMohanty/PlantVillage-Dataset.git"
PV_VARIANTS: Final[tuple[str, ...]] = ("color", "segmented")  # grayscale is not used
PD_REPO: Final[str] = "https://github.com/pratikkayal/PlantDoc-Dataset.git"
LEAF_MAP_URL: Final[str] = (
    "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/leaf_grouping/leaf-map.json"
)

IMAGE_SUFFIXES: Final[frozenset[str]] = frozenset({".jpg", ".jpeg", ".png"})


# --------------------------------------------------------------------- helpers


def run(cmd: list[str], cwd: Path | None = None) -> str:
    """Run a command, echoing it, and return stdout."""
    print(f"  $ {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def image_files(directory: Path) -> list[Path]:
    """Image files directly inside ``directory``, sorted by name."""
    if not directory.is_dir():
        return []
    return sorted(
        (p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()),
        key=lambda p: p.name,
    )


def hash_file_list(paths: list[Path]) -> str:
    """SHA-256 over sorted file names and sizes.

    Names and sizes, not bytes: it detects a partial or drifted checkout at a
    fraction of the cost of hashing 1.5 GB of JPEG.
    """
    digest = hashlib.sha256()
    for p in paths:
        digest.update(p.name.encode("utf-8"))
        digest.update(str(p.stat().st_size).encode("ascii"))
    return digest.hexdigest()


# ---------------------------------------------------------------- downloading


def fetch_plantvillage(force: bool) -> None:
    """Partial-clone PlantVillage, checking out only the variants we use."""
    if PV_DIR.exists() and force:
        shutil.rmtree(PV_DIR)

    if not (PV_DIR / ".git").exists():
        print("Cloning PlantVillage (blobless, sparse: color + segmented only)...")
        PV_DIR.parent.mkdir(parents=True, exist_ok=True)
        run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--sparse",
                "--branch",
                "master",
                PV_REPO,
                str(PV_DIR),
            ]
        )
        run(
            ["git", "sparse-checkout", "set", *(f"raw/{v}" for v in PV_VARIANTS)],
            cwd=PV_DIR,
        )
    else:
        print("PlantVillage clone present, skipping (use --force to re-clone).")

    leaf_map = PV_DIR / "leaf-map.json"
    if not leaf_map.exists() or force:
        print("Downloading leaf-map.json (leaf grouping, metadata only)...")
        with urllib.request.urlopen(LEAF_MAP_URL) as response:
            leaf_map.write_bytes(response.read())


def fetch_plantdoc(force: bool) -> None:
    if PD_DIR.exists() and force:
        shutil.rmtree(PD_DIR)

    if not (PD_DIR / ".git").exists():
        print("Cloning PlantDoc (cropped classification set)...")
        run(["git", "clone", "--branch", "master", PD_REPO, str(PD_DIR)])
    else:
        print("PlantDoc clone present, skipping (use --force to re-clone).")

    recovered = recover_case_collisions()
    if recovered:
        print(f"Recovered {len(recovered)} file(s) shadowed by case-insensitive filenames.")


def recover_case_collisions() -> list[str]:
    """Write out PlantDoc files that a case-insensitive filesystem swallowed.

    Six PlantDoc images share a name with another image up to case — for example
    ``Apple rust leaf/CAR1.jpg`` and ``Apple rust leaf/car1.jpg``. On macOS APFS,
    which is case-insensitive by default, checking out the second overwrites the
    first and the working tree ends up six images short, with no error from git.

    The blobs differ, so these are distinct images, not a duplicated entry in the
    repository. They are written back under a ``__case2`` suffix. (Whether they
    are near-duplicates of each other is a question for the dedup stage, which is
    where it belongs.)

    Returns:
        The recovered paths, relative to the PlantDoc root.
    """
    listing = run(["git", "-C", str(PD_DIR), "ls-files", "-s", "train/", "test/"])
    by_lower: dict[str, list[tuple[str, str]]] = {}
    for line in listing.splitlines():
        meta, _, name = line.partition("\t")
        blob = meta.split()[1]
        by_lower.setdefault(name.lower(), []).append((blob, name))

    recovered: list[str] = []
    for entries in by_lower.values():
        if len(entries) < 2:
            continue
        # Whichever name git checked out last is the one on disk; the others are
        # the casualties. Sort for determinism and keep the first as canonical.
        for index, (blob, name) in enumerate(sorted(entries)[1:], start=2):
            destination = PD_DIR / f"{Path(name).with_suffix('')}__case{index}{Path(name).suffix}"
            if destination.exists():
                continue
            blob_bytes = subprocess.run(
                ["git", "-C", str(PD_DIR), "cat-file", "blob", blob],
                check=True,
                capture_output=True,
            ).stdout
            destination.write_bytes(blob_bytes)
            recovered.append(str(destination.relative_to(PD_DIR)))
    return recovered


# ---------------------------------------------------------------- verification


@dataclass(frozen=True, slots=True)
class Problem:
    """Something that would silently corrupt a downstream number."""

    where: str
    detail: str


def verify_plantvillage(problems: list[Problem]) -> dict[str, object]:
    """Check class coverage, counts, and the color <-> segmented join.

    Experiment 3 builds its background masks by joining a color image to its
    segmented twin. If that join is not total, the background conditions would be
    computed over a different image set than the color condition, and the whole
    ablation would be confounded. So the join is verified here, for all 38
    classes, using exactly the two-stage rule ``src.data.index`` applies: whole
    stem first, then the source-photo suffix where it is unambiguous.

    One segmented image has no color twin at all. It is expected, named in
    ``SEGMENTED_ONLY_ORPHAN``, and reported rather than treated as an error.
    """
    per_class: dict[str, dict[str, object]] = {}
    totals = dict.fromkeys(PV_VARIANTS, 0)
    unmatched_color: list[str] = []
    unmatched_segmented: list[str] = []

    for cls in PLANTVILLAGE_CLASSES:
        entry: dict[str, object] = {}
        files_by_variant: dict[str, list[Path]] = {}

        for variant in PV_VARIANTS:
            directory = PV_DIR / "raw" / variant / cls
            if not directory.is_dir():
                problems.append(Problem(f"{variant}/{cls}", "directory missing"))
                files_by_variant[variant] = []
                continue
            files = image_files(directory)
            files_by_variant[variant] = files
            totals[variant] += len(files)
            entry[f"{variant}_count"] = len(files)
            entry[f"{variant}_sha256"] = hash_file_list(files)

        segmented = files_by_variant.get("segmented", [])
        by_stem = {join_key(p.name): p for p in segmented}
        source_counts = Counter(source_key(p.name) for p in segmented)
        by_source = {
            source_key(p.name): p for p in segmented if source_counts[source_key(p.name)] == 1
        }

        matched: set[str] = set()
        class_unmatched: list[str] = []
        for path in files_by_variant.get("color", []):
            twin = by_stem.get(join_key(path.name)) or by_source.get(source_key(path.name))
            if twin is None:
                class_unmatched.append(f"{cls}/{path.name}")
            else:
                matched.add(twin.name)

        leftover = [f"{cls}/{join_key(p.name)}" for p in segmented if p.name not in matched]
        unmatched_color.extend(class_unmatched)
        unmatched_segmented.extend(leftover)

        entry["joined"] = len(matched)
        entry["unmatched_color"] = len(class_unmatched)
        entry["unmatched_segmented"] = len(leftover)
        per_class[cls] = entry

    if unmatched_color:
        problems.append(
            Problem(
                "plantvillage",
                f"{len(unmatched_color)} color images have no segmented twin under either "
                f"join key, e.g. {unmatched_color[:3]}",
            )
        )

    unexpected_orphans = [p for p in unmatched_segmented if p != SEGMENTED_ONLY_ORPHAN]
    if unexpected_orphans:
        problems.append(
            Problem(
                "plantvillage",
                f"{len(unexpected_orphans)} unexpected segmented-only images, "
                f"e.g. {unexpected_orphans[:3]}",
            )
        )

    for variant, expected in (
        ("color", EXPECTED_PLANTVILLAGE_COLOR_IMAGES),
        ("segmented", EXPECTED_PLANTVILLAGE_SEGMENTED_IMAGES),
    ):
        if totals[variant] != expected:
            problems.append(
                Problem(
                    f"plantvillage/{variant}",
                    f"{totals[variant]} images, expected {expected}",
                )
            )

    return {
        "totals": totals,
        "per_class": per_class,
        "segmented_only": sorted(unmatched_segmented),
    }


def verify_plantdoc(problems: list[Problem]) -> dict[str, object]:
    per_class: dict[str, dict[str, int | str]] = {}
    total = 0

    for cls in PLANTDOC_CLASSES:
        entry: dict[str, int | str] = {}
        files_all: list[Path] = []
        for split in ("train", "test"):
            files = image_files(PD_DIR / split / cls)
            entry[f"{split}_count"] = len(files)
            files_all.extend(files)
        if not files_all:
            problems.append(Problem(f"plantdoc/{cls}", "no images found"))
        entry["sha256"] = hash_file_list(sorted(files_all, key=lambda p: p.name))
        total += len(files_all)
        per_class[cls] = entry

    found = {
        d.name for split in ("train", "test") for d in (PD_DIR / split).glob("*") if d.is_dir()
    }
    unexpected = found - set(PLANTDOC_CLASSES)
    if unexpected:
        problems.append(Problem("plantdoc", f"unexpected class directories: {sorted(unexpected)}"))

    if total != EXPECTED_PLANTDOC_IMAGES:
        problems.append(
            Problem("plantdoc", f"{total} images, expected {EXPECTED_PLANTDOC_IMAGES}")
        )

    return {"total": total, "per_class": per_class}


def git_commit(repo: Path) -> str:
    try:
        return run(["git", "-C", str(repo), "rev-parse", "HEAD"])
    except subprocess.CalledProcessError:
        return "unknown"


# ---------------------------------------------------------------------- main


def build_manifest() -> tuple[dict[str, object], list[Problem]]:
    problems: list[Problem] = []
    print("\nVerifying PlantVillage...")
    pv = verify_plantvillage(problems)
    print("Verifying PlantDoc...")
    pd = verify_plantdoc(problems)

    leaf_map_path = PV_DIR / "leaf-map.json"
    leaf_map_info: dict[str, object] = {"present": leaf_map_path.exists()}
    if leaf_map_path.exists():
        raw = json.loads(leaf_map_path.read_text(encoding="utf-8"))
        leaf_ids = {entry for value in raw.values() for entry in value}
        leaf_map_info |= {
            "url": LEAF_MAP_URL,
            "keys": len(raw),
            "distinct_leaf_ids": len(leaf_ids),
            "sha256": hashlib.sha256(leaf_map_path.read_bytes()).hexdigest(),
        }

    manifest: dict[str, object] = {
        "plantvillage": {
            "repo": PV_REPO,
            "commit": git_commit(PV_DIR),
            "license": "CC-BY-SA-3.0",
            "variants": list(PV_VARIANTS),
            **pv,
        },
        "plantdoc": {
            "repo": PD_REPO,
            "commit": git_commit(PD_DIR),
            "license": "CC-BY-4.0",
            "note": "Cropped classification set; the paper reports 2,598 images, "
            "the repository ships 2,578.",
            **pd,
        },
        "leaf_map": leaf_map_info,
        "problems": [asdict(p) for p in problems],
    }
    return manifest, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="skip fetching, just verify")
    parser.add_argument("--force", action="store_true", help="delete and re-clone")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not args.verify_only:
        fetch_plantvillage(force=args.force)
        fetch_plantdoc(force=args.force)

    manifest, problems = build_manifest()
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    pv_totals = manifest["plantvillage"]["totals"]  # type: ignore[index]
    pd_total = manifest["plantdoc"]["total"]  # type: ignore[index]
    print("\n--- summary ---")
    for variant in PV_VARIANTS:
        print(f"PlantVillage {variant:<10} {pv_totals[variant]:>6,} images")
    print(f"PlantDoc   {'':<12} {pd_total:>6,} images")
    print(f"manifest written to {MANIFEST.relative_to(REPO_ROOT)}")

    if problems:
        print(f"\n{len(problems)} problem(s) found:")
        for p in problems:
            print(f"  ! {p.where}: {p.detail}")
        return 1
    print("\nAll integrity checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
