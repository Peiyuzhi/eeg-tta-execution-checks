"""Label-free prequential stream runner with an explicit commit barrier."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from mi_tta_audit.hashing import canonical_json_bytes, sha256_bytes


class ProtocolTiming(StrEnum):
    """Supported target-state schedules."""

    SOURCE_ONLY = "P0_source"
    STRICT_PAST_ONLY = "P1_strict_past_ea"
    CURRENT_SAMPLE_TRANSDUCTIVE = "D1_current_sample_ea"


class Predictor(Protocol):
    """Read-only predictor contract used by the stream runner."""

    @property
    def state_digest(self) -> str:
        """Return a digest covering all future-prediction state."""

    def predict_proba(self, x: NDArray[np.floating]) -> NDArray[np.float64]:
        """Return one probability per class without mutating state."""


class Adapter(Protocol):
    """Label-free adapter contract."""

    @property
    def observed_count(self) -> int:
        """Return how many target trials have been observed this session."""

    def reset(self, session: str) -> None:
        """Reset all mutable target state."""

    def transform(self, x: NDArray[np.floating]) -> NDArray[np.float64]:
        """Transform one trial without mutating persistent state."""

    def observe(self, x: NDArray[np.floating]) -> None:
        """Update state from one unlabeled trial."""

    def state_digest(self) -> str:
        """Return a digest covering all adapter state."""


@dataclass(frozen=True)
class FeatureStream:
    """A trial stream intentionally containing no target-label field."""

    x: NDArray[np.floating]
    trial_ids: tuple[str, ...]
    subject: int
    sessions: tuple[str, ...]
    runs: tuple[str, ...]
    trial_in_runs: tuple[int, ...]
    event_samples: tuple[int, ...]
    original_trial_in_runs: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        n_trials = len(self.trial_ids)
        if np.asarray(self.x).ndim != 3:
            raise ValueError("x must have shape (trials, channels, samples)")
        lengths = {
            n_trials,
            len(self.x),
            len(self.sessions),
            len(self.runs),
            len(self.trial_in_runs),
            len(self.event_samples),
        }
        if self.original_trial_in_runs is not None:
            lengths.add(len(self.original_trial_in_runs))
        if len(lengths) != 1:
            raise ValueError("feature arrays and metadata lengths differ")
        if len(set(self.trial_ids)) != n_trials:
            raise ValueError("trial_ids must be unique")
        if n_trials == 0:
            raise ValueError("feature stream cannot be empty")


@dataclass(frozen=True)
class PredictionRecord:
    """Immutable committed prediction and state-timing evidence."""

    trial_id: str
    subject: int
    session: str
    run: str
    trial_in_run: int
    original_trial_in_run: int
    event_sample: int
    logical_step: int
    protocol: str
    prediction: int
    probabilities: tuple[float, ...]
    predictor_digest: str
    adapter_digest_at_prediction: str
    adapter_digest_after_update: str
    observed_count_at_prediction: int
    observed_count_after_update: int
    reset_before_prediction: bool
    event_order: tuple[str, ...]

    def content_dict(self) -> dict[str, object]:
        """Return deterministic content used for JSONL and hashing."""
        return asdict(self)


def _validate_probabilities(probabilities: NDArray[np.floating]) -> NDArray[np.float64]:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("predict_proba must return a 1D vector with at least two classes")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("predict_proba returned invalid values")
    if not np.isclose(values.sum(), 1.0, atol=1e-7):
        raise ValueError("predict_proba values must sum to one")
    return values.copy()


def run_prediction_stream(
    stream: FeatureStream,
    predictor: Predictor,
    adapter: Adapter,
    protocol: ProtocolTiming,
) -> list[PredictionRecord]:
    """Run a label-free stream with explicit predict/observe scheduling."""
    records: list[PredictionRecord] = []
    previous_session: str | None = None

    for index, x in enumerate(stream.x):
        session = stream.sessions[index]
        reset = session != previous_session
        if reset:
            adapter.reset(session)
            previous_session = session

        events: list[str] = []
        if protocol is ProtocolTiming.CURRENT_SAMPLE_TRANSDUCTIVE:
            adapter.observe(x)
            events.append("observe")

        predictor_before = predictor.state_digest
        adapter_before_transform = adapter.state_digest()
        observed_at_prediction = adapter.observed_count
        transformed = adapter.transform(x)
        if adapter.state_digest() != adapter_before_transform:
            raise RuntimeError("adapter.transform mutated persistent state")

        probabilities = _validate_probabilities(predictor.predict_proba(transformed))
        if predictor.state_digest != predictor_before:
            raise RuntimeError("predictor mutated persistent state during prediction")

        # Defensive copy above makes this the immutable prediction commit barrier.
        prediction = int(np.argmax(probabilities))
        events.append("predict_recorded")

        if protocol is ProtocolTiming.STRICT_PAST_ONLY:
            adapter.observe(x)
            events.append("observe")
        elif protocol is ProtocolTiming.SOURCE_ONLY:
            if adapter.observed_count != 0:
                raise RuntimeError("source-only protocol changed target state")

        records.append(
            PredictionRecord(
                trial_id=stream.trial_ids[index],
                subject=stream.subject,
                session=session,
                run=stream.runs[index],
                trial_in_run=stream.trial_in_runs[index],
                original_trial_in_run=(
                    stream.trial_in_runs[index]
                    if stream.original_trial_in_runs is None
                    else stream.original_trial_in_runs[index]
                ),
                event_sample=stream.event_samples[index],
                logical_step=index,
                protocol=protocol.value,
                prediction=prediction,
                probabilities=tuple(float(value) for value in probabilities),
                predictor_digest=predictor_before,
                adapter_digest_at_prediction=adapter_before_transform,
                adapter_digest_after_update=adapter.state_digest(),
                observed_count_at_prediction=observed_at_prediction,
                observed_count_after_update=adapter.observed_count,
                reset_before_prediction=reset,
                event_order=tuple(events),
            )
        )

    return records


def prediction_content_digest(records: Sequence[PredictionRecord]) -> str:
    """Hash deterministic prediction content, excluding wall-clock metadata."""
    payload = [record.content_dict() for record in records]
    return sha256_bytes(canonical_json_bytes(payload))
