"""Linear probe on frozen features.

Used for the field-data recovery curve (experiment 5), where fifteen separate
fine-tunes would cost more than the question is worth, and for sensitivity
checks. The probe and the fine-tune are different estimators and their numbers
are not interchangeable, so the offset between them is measured at one shared
operating point and reported next to the curve rather than assumed away.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """A fitted probe and the label order its columns follow."""

    model: LogisticRegression
    labels: tuple[str, ...]

    def predict_logits(self, vectors: np.ndarray) -> np.ndarray:
        """Decision function, shaped ``(n, n_labels)`` even in the binary case."""
        scores = self.model.decision_function(vectors)
        if scores.ndim == 1:  # sklearn collapses the binary case to one column
            scores = np.stack([-scores, scores], axis=1)
        return np.asarray(scores, dtype=np.float32)

    def predict(self, vectors: np.ndarray) -> list[str]:
        return [self.labels[i] for i in self.predict_logits(vectors).argmax(axis=1)]


def fit_probe(
    train_vectors: np.ndarray,
    train_labels: Sequence[str],
    labels: Sequence[str],
    seed: int = 0,
    max_iter: int = 2_000,
    C: float = 1.0,  # noqa: N803 - sklearn's parameter name
) -> ProbeResult:
    """Fit multinomial logistic regression over the full label space.

    ``labels`` fixes the column order and includes classes that may be absent
    from ``train_labels`` — in experiment 5's small subsets most classes are
    absent. Absent classes stay in the output space with near-zero weight, so
    the model can still be scored against the full space instead of quietly
    shrinking the problem.
    """
    present = sorted(set(train_labels))
    if not present:
        raise ValueError("no training labels")

    model = LogisticRegression(
        max_iter=max_iter,
        C=C,
        random_state=seed,
        multi_class="multinomial",
        n_jobs=-1,
    )
    model.fit(train_vectors, list(train_labels))

    if list(model.classes_) == list(labels):
        return ProbeResult(model=model, labels=tuple(labels))

    # Re-expand the coefficient matrix to the full label space, so that column
    # i always means labels[i] no matter which classes this subset contained.
    _expand_to_full_space(model, labels)
    return ProbeResult(model=model, labels=tuple(labels))


def _expand_to_full_space(model: LogisticRegression, labels: Sequence[str]) -> None:
    """Pad a probe fitted on a subset of classes out to the full label space.

    Missing classes get a large negative intercept and zero weights, i.e. the
    model never predicts them — which is the honest behaviour for a class it
    was given no examples of.
    """
    n_features = model.coef_.shape[1]
    full_coef = np.zeros((len(labels), n_features), dtype=model.coef_.dtype)
    full_intercept = np.full(len(labels), -1e3, dtype=model.intercept_.dtype)

    fitted = list(model.classes_)
    if len(fitted) == 2 and model.coef_.shape[0] == 1:
        # Binary fit: sklearn stores one row meaning "the second class".
        rows = {fitted[1]: model.coef_[0]}
        intercepts = {fitted[1]: model.intercept_[0]}
        rows[fitted[0]] = -model.coef_[0]
        intercepts[fitted[0]] = -model.intercept_[0]
    else:
        rows = dict(zip(fitted, model.coef_, strict=True))
        intercepts = dict(zip(fitted, model.intercept_, strict=True))

    for i, label in enumerate(labels):
        if label in rows:
            full_coef[i] = rows[label]
            full_intercept[i] = intercepts[label]

    model.coef_ = full_coef
    model.intercept_ = full_intercept
    model.classes_ = np.array(list(labels), dtype=object)
