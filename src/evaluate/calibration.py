"""Calibration: is the model's confidence worth anything out of domain?

A model that is wrong out of domain but *knows* it is wrong can be deployed
behind a confidence threshold. A model that is wrong and confident cannot, and
that is the actual deployment risk this project is trying to size. So
experiment 4 reports expected calibration error and the confidence gap between
correct and incorrect predictions, in-domain and out-of-domain side by side.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

DEFAULT_N_BINS = 15


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Everything experiment 4 says about confidence, for one evaluation."""

    ece: float
    max_calibration_error: float
    mean_confidence: float
    mean_confidence_correct: float
    mean_confidence_incorrect: float
    confidence_gap: float  # correct minus incorrect; near zero means uninformative
    accuracy: float
    n: int
    n_bins: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def expected_calibration_error(
    confidences: np.ndarray, correct: np.ndarray, n_bins: int = DEFAULT_N_BINS
) -> tuple[float, float, list[dict[str, float]]]:
    """Equal-width-bin ECE, the maximum per-bin gap, and the bins themselves.

    Returns:
        ``(ece, max gap, per-bin records)``. The records feed the reliability
        diagram and let a reader see whether the error comes from a handful of
        sparsely populated bins.
    """
    if confidences.shape != correct.shape:
        raise ValueError("confidences and correct must have the same shape")
    if len(confidences) == 0:
        raise ValueError("nothing to calibrate")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Bin by confidence; the first bin is closed on the left so that a
    # confidence of exactly 0 is not dropped.
    assigned = np.clip(np.digitize(confidences, edges[1:-1], right=False), 0, n_bins - 1)

    ece = 0.0
    worst = 0.0
    records: list[dict[str, float]] = []
    total = len(confidences)

    for b in range(n_bins):
        in_bin = assigned == b
        count = int(in_bin.sum())
        if count == 0:
            records.append(
                {
                    "bin_low": float(edges[b]),
                    "bin_high": float(edges[b + 1]),
                    "count": 0.0,
                    "confidence": float("nan"),
                    "accuracy": float("nan"),
                }
            )
            continue
        bin_confidence = float(confidences[in_bin].mean())
        bin_accuracy = float(correct[in_bin].mean())
        gap = abs(bin_accuracy - bin_confidence)
        ece += (count / total) * gap
        worst = max(worst, gap)
        records.append(
            {
                "bin_low": float(edges[b]),
                "bin_high": float(edges[b + 1]),
                "count": float(count),
                "confidence": bin_confidence,
                "accuracy": bin_accuracy,
            }
        )

    return ece, worst, records


def calibration_report(
    probabilities: np.ndarray,
    y_true_idx: np.ndarray,
    n_bins: int = DEFAULT_N_BINS,
) -> tuple[CalibrationReport, list[dict[str, float]]]:
    """Summarise confidence quality for one set of predictions.

    Args:
        probabilities: ``(n, n_classes)`` softmax outputs.
        y_true_idx: ``(n,)`` integer true class indices.
    """
    if probabilities.ndim != 2:
        raise ValueError(f"expected (n, n_classes), got {probabilities.shape}")

    predicted = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    correct = (predicted == y_true_idx).astype(float)

    ece, worst, records = expected_calibration_error(confidences, correct, n_bins)

    correct_mask = correct.astype(bool)
    mean_correct = float(confidences[correct_mask].mean()) if correct_mask.any() else float("nan")
    mean_incorrect = (
        float(confidences[~correct_mask].mean()) if (~correct_mask).any() else float("nan")
    )

    report = CalibrationReport(
        ece=ece,
        max_calibration_error=worst,
        mean_confidence=float(confidences.mean()),
        mean_confidence_correct=mean_correct,
        mean_confidence_incorrect=mean_incorrect,
        confidence_gap=mean_correct - mean_incorrect,
        accuracy=float(correct.mean()),
        n=len(confidences),
        n_bins=n_bins,
    )
    return report, records


def fit_temperature(
    logits: np.ndarray,
    y_true_idx: np.ndarray,
    max_iter: int = 200,
    lr: float = 0.01,
) -> float:
    """Fit a single temperature by minimising NLL. Validation data only.

    Experiment 4 fits this on the PlantVillage validation split and then asks
    whether it still helps on PlantDoc. If in-domain temperature scaling does
    not transfer, the practical reading is that you cannot calibrate a lab-
    trained model once and trust it in the field.
    """
    logit_tensor = torch.from_numpy(logits.astype(np.float32))
    target = torch.from_numpy(y_true_idx.astype(np.int64))
    log_temperature = torch.zeros(1, requires_grad=True)  # T = exp(0) = 1
    optimiser = torch.optim.LBFGS([log_temperature], lr=lr, max_iter=max_iter)
    loss_fn = torch.nn.CrossEntropyLoss()

    def closure() -> torch.Tensor:
        optimiser.zero_grad()
        loss: torch.Tensor = loss_fn(logit_tensor / log_temperature.exp(), target)
        loss.backward()  # type: ignore[no-untyped-call]
        return loss

    optimiser.step(closure)  # type: ignore[no-untyped-call]
    return float(log_temperature.detach().exp().item())


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Softmax of ``logits / temperature``."""
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    scaled = torch.from_numpy(logits.astype(np.float32)) / temperature
    return torch.softmax(scaled, dim=1).numpy()


def softmax(logits: np.ndarray) -> np.ndarray:
    return torch.softmax(torch.from_numpy(logits.astype(np.float32)), dim=1).numpy()
