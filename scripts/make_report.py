#!/usr/bin/env python3
"""Collect every run's summary into one metrics table and README-ready markdown.

Reads ``results/*/summary.json`` and writes:

    results/metrics.csv           one row per run: macro-F1, accuracy, spread, CI
    results/tables.md             the same, as markdown tables for the README

Runs that have not happened yet are simply absent; nothing is invented, and a
missing run shows as a missing row rather than a blank number that could be
mistaken for a result.

Usage:
    python scripts/make_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

RESULTS = REPO_ROOT / "results"

#: Human-readable label and ordering for the runs that carry headline numbers.
RUN_LABELS: dict[str, str] = {
    "exp1_naive_random": "1. Naive random split (the literature's protocol)",
    "exp2_grouped": "2. Grouped split, no duplicate group spans train/test",
    "exp3a_color": "3a. Full colour image",
    "exp3b_segmented": "3b. Segmented, background removed",
    "exp3c1_background_only": "3c1. Background only (leaf zeroed, silhouette kept)",
    "exp3c2_background_patch": "3c2. Background patch (no silhouette)",
}


def load_summaries() -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for path in sorted(RESULTS.glob("*/summary.json")):
        summaries[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
    return summaries


def supervised_table(summaries: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """One row per supervised run, in the order the README presents them."""
    rows: list[dict[str, Any]] = []
    for name, label in RUN_LABELS.items():
        summary = summaries.get(name)
        if summary is None or "macro_f1" not in summary:
            continue
        macro, acc = summary["macro_f1"], summary["accuracy"]
        interval = summary.get("macro_f1_bootstrap_last_seed", {})
        rows.append(
            {
                "run": name,
                "condition": label,
                "macro_f1_mean": macro["mean"],
                "macro_f1_std": macro["std"],
                "macro_f1_min": macro["min"],
                "macro_f1_max": macro["max"],
                "macro_f1_ci_low": interval.get("macro_f1_ci_low"),
                "macro_f1_ci_high": interval.get("macro_f1_ci_high"),
                "accuracy_mean": acc["mean"],
                "accuracy_std": acc["std"],
                "n_seeds": int(macro["n_seeds"]),
                "n_train": summary.get("n_train"),
                "n_test": summary.get("n_test"),
                "n_classes": summary.get("label_count"),
                "permutation_null_p95": (summary.get("permutation_null") or {}).get("p95"),
            }
        )
    return pd.DataFrame(rows)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    return f"{value:.{digits}f}" if isinstance(value, float) else f"{value:,}"


def markdown_headline(table: pd.DataFrame) -> str:
    if table.empty:
        return "_No supervised runs have completed yet._\n"

    lines = [
        "| Condition | Macro-F1 (mean ± sd over seeds) | 95% CI | Accuracy | Test images |",
        "|---|---|---|---|---|",
    ]
    for _, row in table.iterrows():
        spread = f"{_fmt(row.macro_f1_mean)} ± {_fmt(row.macro_f1_std)}"
        interval = (
            f"[{_fmt(row.macro_f1_ci_low)}, {_fmt(row.macro_f1_ci_high)}]"
            if row.macro_f1_ci_low is not None
            else "—"
        )
        lines.append(
            f"| {row.condition} | {spread} | {interval} | "
            f"{_fmt(row.accuracy_mean)} | {_fmt(int(row.n_test)) if row.n_test else '—'} |"
        )
    return "\n".join(lines) + "\n"


def markdown_dedup(summaries: dict[str, dict[str, Any]]) -> str:
    audit = summaries.get("exp2_dedup_audit")
    if not audit:
        return "_The duplicate audit has not been run yet._\n"

    lines = [
        "| Dataset | Images | Groups | Images in a multi-image group | "
        "Groups straddling a random split | Test images with a train twin |",
        "|---|---|---|---|---|---|",
    ]
    for name, entry in audit.get("datasets", {}).items():
        stats = entry["group_stats"]
        leakage = next(iter(entry["random_split_leakage"].values()))
        lines.append(
            f"| {name} | {stats['n_images']:,} | {stats['n_groups']:,} | "
            f"{stats['images_in_multi_groups']:,} | {leakage['groups_crossing']:,} | "
            f"{leakage['test_images_with_a_train_twin']:,} |"
        )
    return "\n".join(lines) + "\n"


def markdown_crossdomain(summaries: dict[str, dict[str, Any]]) -> str:
    cross = summaries.get("exp4_crossdomain")
    if not cross:
        return "_The cross-domain evaluation has not been run yet._\n"

    lines = [
        "| Label space | Logit handling | Macro-F1 (mean ± sd) | 95% CI | Accuracy |",
        "|---|---|---|---|---|",
    ]
    for space, entry in cross.get("label_spaces", {}).items():
        for mode, result in entry["modes"].items():
            macro, acc = result["macro_f1"], result["accuracy"]
            interval = result.get("macro_f1_bootstrap_last_seed", {})
            lines.append(
                f"| {space.upper().replace('_', '-')} ({entry['n_classes']} classes) | {mode} | "
                f"{_fmt(macro['mean'])} ± {_fmt(macro['std'])} | "
                f"[{_fmt(interval.get('macro_f1_ci_low'))}, "
                f"{_fmt(interval.get('macro_f1_ci_high'))}] | {_fmt(acc['mean'])} |"
            )
    return "\n".join(lines) + "\n"


def markdown_calibration(summaries: dict[str, dict[str, Any]]) -> str:
    cross = summaries.get("exp4_crossdomain")
    calibration = (cross or {}).get("calibration")
    if not calibration:
        return "_Calibration has not been computed yet._\n"

    lines = [
        "| | Accuracy | ECE | Mean confidence when right | Mean confidence when wrong |",
        "|---|---|---|---|---|",
    ]
    labelled = (
        ("in_domain", "PlantVillage (in domain)"),
        ("out_of_domain", "PlantDoc (field)"),
    )
    for key, label in labelled:
        entry = calibration.get(key)
        if not entry:
            continue
        lines.append(
            f"| {label} | {_fmt(entry['accuracy'])} | {_fmt(entry['ece'])} | "
            f"{_fmt(entry['mean_confidence_correct'], 3)} | "
            f"{_fmt(entry['mean_confidence_incorrect'], 3)} |"
        )
    return "\n".join(lines) + "\n"


def markdown_fieldcurve(summaries: dict[str, dict[str, Any]]) -> str:
    curve = summaries.get("exp5_fieldcurve")
    if not curve:
        return "_The field-data curve has not been run yet._\n"

    lines = [
        "| Field labels used | Fraction of pool | Classes represented | Method | Macro-F1 |",
        "|---|---|---|---|---|",
    ]
    for point in curve.get("points", []):
        macro = point["macro_f1"]
        lines.append(
            f"| {point['n_labels']:,} | {point['fraction']:.0%} | "
            f"{point['n_classes_represented']:.0f} / {curve['n_classes']} | {point['method']} | "
            f"{_fmt(macro['mean'])} ± {_fmt(macro['std'])} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    summaries = load_summaries()
    if not summaries:
        print("no results yet; run scripts/run_all.sh first")
        return 1

    table = supervised_table(summaries)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "metrics.csv", index=False)

    sections = [
        ("Headline results", markdown_headline(table)),
        ("Near-duplicate audit", markdown_dedup(summaries)),
        ("Cross-domain evaluation", markdown_crossdomain(summaries)),
        ("Calibration", markdown_calibration(summaries)),
        ("Field-data recovery", markdown_fieldcurve(summaries)),
    ]
    document = "\n".join(f"## {title}\n\n{body}" for title, body in sections)
    (RESULTS / "tables.md").write_text(document, encoding="utf-8")

    print(f"runs found: {', '.join(sorted(summaries))}")
    print(f"wrote {(RESULTS / 'metrics.csv').relative_to(REPO_ROOT)} and tables.md")
    if not table.empty:
        print()
        print(markdown_headline(table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
