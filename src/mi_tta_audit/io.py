"""Deterministic artifact I/O for the stage-3 pipeline."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mi_tta_audit.hashing import canonical_json_bytes
from mi_tta_audit.metrics import LabelVault
from mi_tta_audit.stream import FeatureStream, PredictionRecord


def write_json(path: Path, value: Any) -> None:
    """Write canonical JSON atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(canonical_json_bytes(value) + b"\n")
    temporary.replace(path)


def write_jsonl(path: Path, rows: Sequence[dict[str, object]]) -> None:
    """Write canonical JSON Lines atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        for row in rows:
            handle.write(canonical_json_bytes(row) + b"\n")
    temporary.replace(path)


def load_feature_stream(path: Path) -> FeatureStream:
    """Load a label-free feature store."""
    with np.load(path, allow_pickle=False) as payload:
        return FeatureStream(
            x=np.asarray(payload["x"]),
            trial_ids=tuple(str(value) for value in payload["trial_ids"]),
            subject=int(np.asarray(payload["subject"]).item()),
            sessions=tuple(str(value) for value in payload["sessions"]),
            runs=tuple(str(value) for value in payload["runs"]),
            trial_in_runs=tuple(int(value) for value in payload["trial_in_runs"]),
            event_samples=tuple(int(value) for value in payload["event_samples"]),
            original_trial_in_runs=tuple(
                int(value) for value in payload["original_trial_in_runs"]
            ),
        )


def load_label_vault(path: Path) -> LabelVault:
    """Load evaluator-only labels and artifact-free score flags."""
    with np.load(path, allow_pickle=False) as payload:
        return LabelVault(
            trial_ids=tuple(str(value) for value in payload["trial_ids"]),
            labels=tuple(int(value) for value in payload["labels"]),
            score_eligible=tuple(bool(value) for value in payload["score_eligible"]),
        )


def load_prediction_records(path: Path) -> list[PredictionRecord]:
    """Load committed prediction records from JSONL."""
    records: list[PredictionRecord] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            value = json.loads(line)
            value["probabilities"] = tuple(value["probabilities"])
            value["event_order"] = tuple(value["event_order"])
            records.append(PredictionRecord(**value))
    return records
