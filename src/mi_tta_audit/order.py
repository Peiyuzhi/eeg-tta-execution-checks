"""Trial-order manifest types and validation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class TrialOrderRow:
    """Public, label-free trial-order metadata."""

    subject: int
    session: str
    run: str
    trial_in_run: int
    event_sample: int
    trial_id: str
    original_trial_in_run: int | None = None


def validate_trial_order(rows: Sequence[TrialOrderRow]) -> None:
    """Validate unique IDs and monotonic order within each subject/session/run."""
    if not rows:
        raise ValueError("trial-order manifest cannot be empty")
    trial_ids = [row.trial_id for row in rows]
    if len(set(trial_ids)) != len(trial_ids):
        raise ValueError("trial_id values must be unique")

    previous_by_run: dict[tuple[int, str, str], TrialOrderRow] = {}
    for row in rows:
        key = (row.subject, row.session, row.run)
        previous = previous_by_run.get(key)
        if previous is not None:
            if row.trial_in_run != previous.trial_in_run + 1:
                raise ValueError("trial_in_run is not contiguous")
            if row.event_sample <= previous.event_sample:
                raise ValueError("event_sample is not strictly increasing")
            if (
                row.original_trial_in_run is not None
                and previous.original_trial_in_run is not None
                and row.original_trial_in_run <= previous.original_trial_in_run
            ):
                raise ValueError("original_trial_in_run is not strictly increasing")
        elif row.trial_in_run != 0:
            raise ValueError("first trial_in_run must be zero")
        previous_by_run[key] = row
