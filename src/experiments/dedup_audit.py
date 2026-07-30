"""Experiment 2, first half: how many near-duplicates are there, and who leaks?

Trains nothing. It answers four questions and writes them to ``results/``:

1. How many near-duplicate pairs and groups does each dataset contain?
2. How many of those groups straddle a naive random split — i.e. how many test
   images have a twin the model was trained on?
3. Does our clustering agree with ``leaf-map.json``, the leaf-identity map
   published with PlantVillage?
4. Does PlantDoc's own train/test split leak? It ships as bounding-box crops, so
   several images routinely come from one source photograph.

Question 3 is the honesty check on questions 1 and 2. If our clustering and the
published map disagree badly, that is reported as a limitation rather than
smoothed over by moving thresholds.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import Config
from src.data.splits import count_groups_crossing, group_stats, random_stratified_split
from src.dedup.audit import agreement_with_leaf_map
from src.dedup.similarity import similarity_quantiles
from src.pipeline import load_dataset, load_grouping, write_json


def run(config: Config, verbose: bool = True) -> dict[str, Any]:
    say = print if verbose else (lambda *_: None)
    config.write_provenance()
    out_dir = config.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    dedup_cfg = dict(config.get("dedup", {}))
    report: dict[str, Any] = {"name": config.name, "config_hash": config.hash, "datasets": {}}

    for name in config.get("datasets", ["plantvillage", "plantdoc"]):
        say(f"[{name}]")
        dataset = load_dataset(name)
        grouping = load_grouping(
            dataset,
            fallback_hamming=int(dedup_cfg.get("fallback_hamming", 4)),
            fallback_cosine=float(dedup_cfg.get("fallback_cosine", 0.97)),
        )
        labels = dataset.labels
        stats = group_stats(grouping.groups, labels)

        say(
            f"  {stats.n_images:,} images -> {stats.n_groups:,} groups; "
            f"{stats.images_in_multi_groups:,} images sit in a multi-image group; "
            f"largest group {stats.largest_group}"
        )
        if stats.cross_label_groups:
            say(
                f"  {stats.cross_label_groups:,} groups contain more than one class label "
                f"(label error, or two genuinely different images merged)"
            )

        entry: dict[str, Any] = {
            "grouping": grouping.as_dict(),
            "group_stats": stats.as_dict(),
            "similarity_quantiles": {
                str(q): v
                for q, v in similarity_quantiles(dataset.embeddings.normalised()).items()
            },
        }

        # How much a naive random split leaks, averaged over the seeds the
        # supervised runs use. This is the number experiment 1 must be read
        # against.
        leakage_by_seed = {}
        for seed in config.seeds:
            assignment = random_stratified_split(labels, seed=seed)
            leakage_by_seed[seed] = count_groups_crossing(assignment, grouping.groups)
        entry["random_split_leakage"] = leakage_by_seed
        first = leakage_by_seed[config.seeds[0]]
        say(
            f"  naive random split (seed {config.seeds[0]}): "
            f"{first['groups_crossing']:,} groups straddle it, "
            f"{first['test_images_with_a_train_twin']:,} test images have a train twin "
            f"({first['test_images_with_a_train_twin'] / max(stats.n_images, 1):.1%} of all images)"
        )

        if dataset.index["leaf_id"].notna().any():
            agreement = agreement_with_leaf_map(grouping.groups, dataset.index)
            entry["leaf_map_agreement"] = agreement
            say(
                f"  vs leaf-map.json on {agreement['covered_images']:,} covered images: "
                f"pair precision {agreement['precision']:.3f}, recall {agreement['recall']:.3f}, "
                f"ARI {agreement['adjusted_rand_index']:.3f}"
            )
        else:
            entry["leaf_map_agreement"] = None
            say("  no leaf map for this dataset; thresholds transferred, not fitted")

        if name == "plantdoc" and config.get("audit_upstream_plantdoc_split"):
            entry["upstream_split_leakage"] = _audit_upstream_split(dataset.index, grouping.groups)
            upstream = entry["upstream_split_leakage"]
            say(
                f"  PlantDoc's own train/test split: {upstream['groups_crossing']:,} groups "
                f"straddle it, {upstream['test_images_with_a_train_twin']:,} of its "
                f"{upstream['n_test']:,} test images have a twin in its train set"
            )

        _write_group_sizes(grouping.groups, out_dir / f"group_sizes_{name}.csv")
        report["datasets"][name] = entry

    write_json(report, out_dir / "summary.json")
    say(f"wrote {out_dir}")
    return report


def _audit_upstream_split(index: pd.DataFrame, groups: pd.Series) -> dict[str, int]:
    """Measure leakage in PlantDoc's shipped train/test split.

    We do not use that split — it is not group-safe — but reporting its leakage
    matters, because published PlantDoc numbers were computed on it.
    """
    assignment = pd.Series(
        index["orig_split"].astype(str).to_numpy(),
        index=index["image_id"].astype(str),
        name="split",
    )
    counts = count_groups_crossing(assignment, groups)
    counts["n_test"] = int((assignment == "test").sum())
    return counts


def _write_group_sizes(groups: pd.Series, path: str | Any) -> None:
    sizes = groups.value_counts().value_counts().sort_index()
    frame = sizes.rename_axis("group_size").reset_index(name="n_groups")
    frame["n_images"] = frame["group_size"] * frame["n_groups"]
    frame.to_csv(path, index=False)
