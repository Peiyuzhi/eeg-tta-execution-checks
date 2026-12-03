"""Evaluator-only label vault and deterministic metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
)

from mi_tta_audit.stream import PredictionRecord


@dataclass(frozen=True)
class LabelVault:
    """Labels and score masks that are joined only after prediction commit."""

    trial_ids: tuple[str, ...]
    labels: tuple[int, ...]
    score_eligible: tuple[bool, ...] | None = None

    def __post_init__(self) -> None:
        if len(self.trial_ids) != len(self.labels):
            raise ValueError("label trial_ids and labels lengths differ")
        if self.score_eligible is not None and len(self.score_eligible) != len(self.labels):
            raise ValueError("score_eligible length differs from labels")
        if len(set(self.trial_ids)) != len(self.trial_ids):
            raise ValueError("label trial_ids must be unique")


def evaluate_predictions(
    records: Sequence[PredictionRecord], label_vault: LabelVault
) -> dict[str, float | int]:
    """Join committed predictions to labels and score eligible trials."""
    prediction_by_id = {record.trial_id: record.prediction for record in records}
    if len(prediction_by_id) != len(records):
        raise ValueError("prediction trial_ids are not unique")
    if set(prediction_by_id) != set(label_vault.trial_ids):
        raise ValueError("prediction and label trial_ids do not match exactly")

    eligible = (
        np.ones(len(label_vault.labels), dtype=bool)
        if label_vault.score_eligible is None
        else np.asarray(label_vault.score_eligible, dtype=bool)
    )
    if not eligible.any():
        raise ValueError("no score-eligible trials")
    y_true = np.asarray(label_vault.labels, dtype=int)[eligible]
    y_pred = np.asarray(
        [prediction_by_id[trial_id] for trial_id in label_vault.trial_ids], dtype=int
    )[eligible]

    return {
        "n_predictions": len(records),
        "n_scored": int(eligible.sum()),
        "n_masked_artifact": int((~eligible).sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }
