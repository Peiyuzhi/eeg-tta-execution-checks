"""BNCI2014-001 download, direct MAT parsing, and label-vault materialization."""

from __future__ import annotations

import csv
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from moabb.datasets import BNCI2014_001
from scipy.io import loadmat
from scipy.signal import butter, sosfilt

from mi_tta_audit.hashing import sha256_file
from mi_tta_audit.io import write_json
from mi_tta_audit.order import TrialOrderRow, validate_trial_order

EEG_CHANNELS = (
    "Fz",
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
    "P1",
    "Pz",
    "P2",
    "POz",
)
SUBJECTS = tuple(range(1, 10))
SFREQ = 250.0


def _task_runs(mat_path: Path) -> list[Any]:
    data = loadmat(mat_path, struct_as_record=False, squeeze_me=True)["data"]
    runs = []
    for run in np.atleast_1d(data):
        if np.atleast_1d(run.trial).size > 0:
            runs.append(run)
    if len(runs) != 6:
        raise ValueError(f"expected 6 task runs in {mat_path}, found {len(runs)}")
    return runs


def _causal_trial(
    run: Any,
    event_sample: int,
    sos: np.ndarray,
) -> np.ndarray:
    fs = float(run.fs)
    if not np.isclose(fs, SFREQ):
        raise ValueError(f"expected {SFREQ} Hz, found {fs}")
    context_stop = event_sample + int(6.0 * fs)
    signal = np.asarray(run.X[event_sample:context_stop, : len(EEG_CHANNELS)], dtype=np.float64)
    if signal.shape != (1500, len(EEG_CHANNELS)):
        raise ValueError(f"unexpected six-second context shape {signal.shape}")
    signal *= 1e-6  # BNCI MAT stores microvolts; model input is volts.
    filtered = sosfilt(sos, signal, axis=0)
    trial = filtered[int(2.0 * fs) : int(6.0 * fs)].T
    if trial.shape != (len(EEG_CHANNELS), 1000):
        raise ValueError(f"unexpected trial shape {trial.shape}")
    return trial.astype(np.float32)


def _session_name(path: Path) -> str:
    stem = path.stem
    if stem.endswith("T"):
        return "0train"
    if stem.endswith("E"):
        return "1test"
    raise ValueError(f"cannot infer session from {path.name}")


def prepare_subject(
    subject: int,
    raw_dir: Path,
    feature_dir: Path,
    label_dir: Path,
) -> tuple[list[TrialOrderRow], list[dict[str, object]]]:
    """Download and materialize one subject while preserving all LR artifact trials."""
    if subject not in SUBJECTS:
        raise ValueError(f"subject must be one of {SUBJECTS}")
    raw_dir.mkdir(parents=True, exist_ok=True)
    dataset = BNCI2014_001()
    paths = [
        Path(path)
        for path in dataset.data_path(
            subject, path=str(raw_dir), update_path=False, force_update=False, verbose=False
        )
    ]
    if len(paths) != 2:
        raise ValueError(f"expected two MAT files for subject {subject}, found {len(paths)}")

    sos = butter(4, (8.0, 35.0), btype="bandpass", fs=SFREQ, output="sos")
    trials: list[np.ndarray] = []
    labels: list[int] = []
    eligible: list[bool] = []
    trial_ids: list[str] = []
    sessions: list[str] = []
    run_ids: list[str] = []
    trial_in_runs: list[int] = []
    original_trial_in_runs: list[int] = []
    event_samples: list[int] = []
    order_rows: list[TrialOrderRow] = []

    for mat_path in sorted(paths, key=lambda path: _session_name(path)):
        session = _session_name(mat_path)
        for run_index, run in enumerate(_task_runs(mat_path)):
            run_labels = np.atleast_1d(run.y).astype(int)
            run_samples = np.atleast_1d(run.trial).astype(int) - 1
            run_artifacts = np.atleast_1d(run.artifacts).astype(bool)
            if not (len(run_labels) == len(run_samples) == len(run_artifacts) == 48):
                raise ValueError("run labels, samples, and artifact flags must each have length 48")

            stream_trial_index = 0
            for original_index, (label, event_sample, artifact) in enumerate(
                zip(run_labels, run_samples, run_artifacts, strict=True)
            ):
                if label not in (1, 2):
                    continue
                trial_id = (
                    f"BNCI2014-001_s{subject:02d}_{session}_r{run_index}_o{original_index:03d}"
                )
                trials.append(_causal_trial(run, int(event_sample), sos))
                labels.append(int(label - 1))
                eligible.append(not bool(artifact))
                trial_ids.append(trial_id)
                sessions.append(session)
                run_ids.append(str(run_index))
                trial_in_runs.append(stream_trial_index)
                original_trial_in_runs.append(original_index)
                event_samples.append(int(event_sample))
                order_rows.append(
                    TrialOrderRow(
                        subject=subject,
                        session=session,
                        run=str(run_index),
                        trial_in_run=stream_trial_index,
                        event_sample=int(event_sample),
                        trial_id=trial_id,
                        original_trial_in_run=original_index,
                    )
                )
                stream_trial_index += 1
            if stream_trial_index != 24:
                raise ValueError(f"expected 24 LR trials in run, found {stream_trial_index}")

    validate_trial_order(order_rows)
    x = np.stack(trials)
    if x.shape != (288, len(EEG_CHANNELS), 1000):
        raise ValueError(f"subject {subject} has unexpected LR shape {x.shape}")
    if labels.count(0) != 144 or labels.count(1) != 144:
        raise ValueError(f"subject {subject} does not have 144 trials per LR class")

    feature_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        feature_dir / f"sub-{subject:02d}.npz",
        x=x,
        trial_ids=np.asarray(trial_ids),
        subject=np.asarray(subject),
        sessions=np.asarray(sessions),
        runs=np.asarray(run_ids),
        trial_in_runs=np.asarray(trial_in_runs, dtype=np.int16),
        original_trial_in_runs=np.asarray(original_trial_in_runs, dtype=np.int16),
        event_samples=np.asarray(event_samples, dtype=np.int64),
        sfreq=np.asarray(SFREQ),
        channels=np.asarray(EEG_CHANNELS),
        preprocessing_causality=np.asarray("trial_local_forward_iir_with_2s_past_context"),
    )
    np.savez_compressed(
        label_dir / f"sub-{subject:02d}.npz",
        trial_ids=np.asarray(trial_ids),
        labels=np.asarray(labels, dtype=np.int8),
        score_eligible=np.asarray(eligible, dtype=bool),
    )

    raw_files = [
        {
            "subject": subject,
            "session": _session_name(path),
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "source": f"https://lampx.tugraz.at/~bci/database/001-2014/{path.name}",
        }
        for path in paths
    ]
    return order_rows, raw_files


def prepare_dataset(
    subjects: Sequence[int],
    raw_dir: Path,
    feature_dir: Path,
    label_dir: Path,
    manifest_dir: Path,
    progress: Callable[[int], None] | None = None,
) -> dict[str, object]:
    """Materialize requested subjects and write label-free order/raw manifests."""
    selected = tuple(subjects)
    if len(set(selected)) != len(selected):
        raise ValueError("subjects must be unique")
    all_rows: list[TrialOrderRow] = []
    raw_files: list[dict[str, object]] = []
    for subject in selected:
        rows, files = prepare_subject(subject, raw_dir, feature_dir, label_dir)
        all_rows.extend(rows)
        raw_files.extend(files)
        if progress is not None:
            progress(subject)

    validate_trial_order(all_rows)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    csv_path = manifest_dir / "trials.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(asdict(all_rows[0]).keys())
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(row) for row in all_rows)
    write_json(manifest_dir / "raw_files.json", raw_files)
    summary = {
        "dataset": "BNCI2014-001",
        "subjects": list(selected),
        "n_subjects": len(selected),
        "n_trials": len(all_rows),
        "n_channels": len(EEG_CHANNELS),
        "n_samples": 1000,
        "sfreq": SFREQ,
        "classes": ["left_hand", "right_hand"],
        "labels_in_public_manifest": False,
        "artifact_flags_in_public_manifest": False,
        "artifact_trials_kept_in_stream": True,
        "preprocessing_causality": "trial_local_forward_iir_with_2s_past_context",
        "moabb_metadata_used_as_ground_truth": False,
    }
    write_json(manifest_dir / "dataset_summary.json", summary)
    return summary

