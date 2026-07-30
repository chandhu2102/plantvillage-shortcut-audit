"""Metrics, with macro-F1 as the headline and group-level bootstrap intervals.

Two choices here are load-bearing.

**Macro-F1, not accuracy.** PlantVillage class sizes span roughly 150 to 5,500
images. Accuracy is dominated by the large classes and would hide a model that
never gets a rare disease right, so accuracy is only ever reported beside
macro-F1, never instead of it.

**Bootstrap resampling over groups, not images.** The whole point of this
project is that images are not independent — near-duplicates of the same leaf
travel together. Resampling images would treat five photographs of one leaf as
five independent observations and produce intervals that are far too narrow,
which is the same mistake as the random split, just applied to the error bars.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

DEFAULT_BOOTSTRAP_RESAMPLES = 1_000

#: Label vectors arrive as python sequences, pandas Series or numpy arrays of
#: strings, depending on whether they came from a DataFrame column or a
#: bootstrap resample. All three are acceptable everywhere in this module.
Labels = Sequence[str] | pd.Series | np.ndarray


@dataclass(frozen=True, slots=True)
class Interval:
    """A point estimate with a percentile bootstrap interval."""

    point: float
    low: float
    high: float
    n_resamples: int

    def as_dict(self, prefix: str) -> dict[str, float | int]:
        return {
            prefix: self.point,
            f"{prefix}_ci_low": self.low,
            f"{prefix}_ci_high": self.high,
            f"{prefix}_n_resamples": self.n_resamples,
        }

    def __str__(self) -> str:
        return f"{self.point:.4f} [{self.low:.4f}, {self.high:.4f}]"


def macro_f1(y_true: Labels, y_pred: Labels, labels: Sequence[str]) -> float:
    """Macro-F1 over ``labels``, counting absent classes as zero.

    ``labels`` is passed explicitly so the macro average is taken over the whole
    label space rather than over whichever classes happen to appear in this
    split. A class the model never predicts must cost it, not vanish.
    """
    return float(
        f1_score(list(y_true), list(y_pred), labels=list(labels), average="macro", zero_division=0)
    )


def accuracy(y_true: Labels, y_pred: Labels) -> float:
    truth = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    return float((truth == predicted).mean()) if len(truth) else 0.0


def per_class_table(y_true: Labels, y_pred: Labels, labels: Sequence[str]) -> pd.DataFrame:
    """Per-class precision, recall, F1 and support, in ``labels`` order."""
    truth = np.asarray(y_true)
    predicted = np.asarray(y_pred)

    rows = []
    for label in labels:
        is_true = truth == label
        is_pred = predicted == label
        true_positives = int((is_true & is_pred).sum())
        precision = true_positives / int(is_pred.sum()) if is_pred.any() else 0.0
        recall = true_positives / int(is_true.sum()) if is_true.any() else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(is_true.sum()),
                "n_predicted": int(is_pred.sum()),
            }
        )
    return pd.DataFrame(rows)


def confusion(y_true: Labels, y_pred: Labels, labels: Sequence[str]) -> pd.DataFrame:
    matrix = confusion_matrix(list(y_true), list(y_pred), labels=list(labels))
    return pd.DataFrame(matrix, index=list(labels), columns=list(labels))


def bootstrap_macro_f1(
    y_true: Labels,
    y_pred: Labels,
    groups: Labels,
    labels: Sequence[str],
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    alpha: float = 0.05,
) -> Interval:
    """Percentile bootstrap interval for macro-F1, resampling whole groups.

    Args:
        groups: duplicate-group id per test image. Groups are drawn with
            replacement and all their members come along, which is what keeps
            the interval honest about within-group dependence.
        alpha: two-sided miscoverage; 0.05 gives a 95% interval.
    """
    truth = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    group_array = np.asarray(groups)
    if not (len(truth) == len(predicted) == len(group_array)):
        raise ValueError("y_true, y_pred and groups must be the same length")
    if len(truth) == 0:
        raise ValueError("nothing to bootstrap")

    point = macro_f1(truth, predicted, labels)

    unique_groups, inverse = np.unique(group_array, return_inverse=True)
    members: list[np.ndarray] = [
        np.nonzero(inverse == g)[0] for g in range(len(unique_groups))
    ]

    rng = np.random.default_rng(seed)
    scores = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        drawn = rng.integers(0, len(unique_groups), size=len(unique_groups))
        rows = np.concatenate([members[g] for g in drawn])
        scores[i] = macro_f1(truth[rows], predicted[rows], labels)

    return Interval(
        point=point,
        low=float(np.quantile(scores, alpha / 2)),
        high=float(np.quantile(scores, 1 - alpha / 2)),
        n_resamples=n_resamples,
    )


def bootstrap_difference(
    y_true: Labels,
    pred_a: Labels,
    pred_b: Labels,
    groups: Labels,
    labels: Sequence[str],
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    alpha: float = 0.05,
) -> Interval:
    """Interval for ``macroF1(a) - macroF1(b)`` on the same test set.

    Paired: both models are scored on the same resample, so the interval
    reflects the difference rather than the sum of two independent noises. This
    is what the headline comparisons (naive vs grouped, color vs background)
    report, because two overlapping marginal intervals do not by themselves
    settle whether a difference is real.
    """
    truth = np.asarray(y_true)
    a = np.asarray(pred_a)
    b = np.asarray(pred_b)
    group_array = np.asarray(groups)

    point = macro_f1(truth, a, labels) - macro_f1(truth, b, labels)

    unique_groups, inverse = np.unique(group_array, return_inverse=True)
    members = [np.nonzero(inverse == g)[0] for g in range(len(unique_groups))]

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        drawn = rng.integers(0, len(unique_groups), size=len(unique_groups))
        rows = np.concatenate([members[g] for g in drawn])
        diffs[i] = macro_f1(truth[rows], a[rows], labels) - macro_f1(truth[rows], b[rows], labels)

    return Interval(
        point=point,
        low=float(np.quantile(diffs, alpha / 2)),
        high=float(np.quantile(diffs, 1 - alpha / 2)),
        n_resamples=n_resamples,
    )


def permutation_null_macro_f1(
    y_true: Labels,
    labels: Sequence[str],
    n_permutations: int = 20,
    seed: int = 0,
) -> dict[str, float]:
    """Empirical chance level for macro-F1 under this class distribution.

    ``1/38`` is not the right chance baseline for macro-F1 on an imbalanced
    problem. This shuffles the labels and scores the shuffle, giving the
    distribution a model that has learned nothing would produce. Experiment 3's
    background-only condition is judged "above chance" against the 95th
    percentile of this, not against a nominal figure.
    """
    truth = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    scores = np.empty(n_permutations, dtype=float)
    for i in range(n_permutations):
        shuffled = rng.permutation(truth)
        scores[i] = macro_f1(truth, shuffled, labels)
    return {
        "mean": float(scores.mean()),
        "p95": float(np.quantile(scores, 0.95)),
        "max": float(scores.max()),
        "n_permutations": float(n_permutations),
    }


def summarise_seeds(values: Sequence[float]) -> dict[str, float]:
    """Mean, spread and range across seeds.

    Reported instead of a single seed everywhere, because a difference smaller
    than the seed-to-seed spread is not a finding.
    """
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError("no values to summarise")
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
        "n_seeds": float(array.size),
    }
