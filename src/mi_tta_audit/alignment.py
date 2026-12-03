"""Explicit-state Euclidean-alignment adapters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mi_tta_audit.hashing import array_digest, canonical_json_bytes, sha256_bytes

FloatArray = NDArray[np.float64]


def _validate_trial(x: NDArray[np.floating]) -> FloatArray:
    trial = np.asarray(x, dtype=np.float64)
    if trial.ndim != 2:
        raise ValueError(f"trial must have shape (channels, samples), got {trial.shape}")
    if trial.shape[0] < 1 or trial.shape[1] < 2:
        raise ValueError("trial needs at least one channel and two samples")
    if not np.isfinite(trial).all():
        raise ValueError("trial contains non-finite values")
    return trial


def trial_covariance(x: NDArray[np.floating]) -> FloatArray:
    """Compute a demeaned empirical channel covariance for one trial."""
    trial = _validate_trial(x)
    centered = trial - trial.mean(axis=1, keepdims=True)
    return centered @ centered.T / float(trial.shape[1] - 1)


def inverse_sqrt_spd(matrix: NDArray[np.floating], epsilon: float) -> FloatArray:
    """Return a symmetrized, relatively regularized inverse SPD square root."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    covariance = np.asarray(matrix, dtype=np.float64)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError("matrix must be square")
    covariance = (covariance + covariance.T) / 2.0
    scale = max(float(np.trace(covariance)) / covariance.shape[0], np.finfo(float).tiny)
    floor = epsilon * scale
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, floor)
    return (eigenvectors * eigenvalues**-0.5) @ eigenvectors.T


@dataclass
class NoOpAdapter:
    """Immutable adapter for a source-only stream."""

    @property
    def observed_count(self) -> int:
        """Return zero because source-only never observes target state."""
        return 0

    def reset(self, session: str) -> None:
        """Accept a session boundary without retaining it."""
        del session

    def transform(self, x: NDArray[np.floating]) -> FloatArray:
        """Return a defensive copy without changing state."""
        return _validate_trial(x).copy()

    def observe(self, x: NDArray[np.floating]) -> None:
        """Reject accidental state updates in source-only mode."""
        del x
        raise RuntimeError("source-only adapter must not observe target trials")

    def state_digest(self) -> str:
        """Return the constant adapter-state digest."""
        return sha256_bytes(b"NoOpAdapter:v1")


class FrozenEuclideanAlignment:
    """Source-only adapter using one source-fitted immutable reference."""

    def __init__(self, reference: NDArray[np.floating], epsilon: float = 1e-7) -> None:
        validated = RunningEuclideanAlignment._validate_reference(reference)
        if validated is None:
            raise ValueError("reference is required")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        self._reference = validated
        self._epsilon = float(epsilon)
        self._whitener = inverse_sqrt_spd(validated, epsilon)

    @property
    def observed_count(self) -> int:
        """Return zero because the reference is frozen before deployment."""
        return 0

    def reset(self, session: str) -> None:
        """Accept a boundary without changing frozen state."""
        del session

    def transform(self, x: NDArray[np.floating]) -> FloatArray:
        """Apply the frozen source reference without changing state."""
        trial = _validate_trial(x)
        if trial.shape[0] != self._reference.shape[0]:
            raise ValueError("reference and trial channel counts differ")
        return self._whitener @ trial

    def observe(self, x: NDArray[np.floating]) -> None:
        """Reject accidental target-state writes."""
        del x
        raise RuntimeError("frozen source adapter must not observe target trials")

    def state_digest(self) -> str:
        """Hash the frozen reference and numerical regularization."""
        payload = {
            "adapter": "FrozenEuclideanAlignment:v1",
            "epsilon": self._epsilon,
            "reference": array_digest(self._reference),
        }
        return sha256_bytes(canonical_json_bytes(payload))


class RunningEuclideanAlignment:
    """Running EA whose only mutable operation is :meth:`observe`."""

    def __init__(
        self,
        epsilon: float = 1e-7,
        fallback_reference: NDArray[np.floating] | None = None,
    ) -> None:
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        self._epsilon = float(epsilon)
        self._fallback_reference = self._validate_reference(fallback_reference)
        self._covariance_sum: FloatArray | None = None
        self._observed_count = 0

    @staticmethod
    def _validate_reference(
        reference: NDArray[np.floating] | None,
    ) -> FloatArray | None:
        if reference is None:
            return None
        matrix = np.asarray(reference, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("fallback_reference must be square")
        if not np.isfinite(matrix).all():
            raise ValueError("fallback_reference contains non-finite values")
        return ((matrix + matrix.T) / 2.0).copy()

    @property
    def observed_count(self) -> int:
        """Return the number of target trials explicitly observed this session."""
        return self._observed_count

    @property
    def reference_covariance(self) -> FloatArray | None:
        """Return a defensive copy of the active target running reference."""
        if self._covariance_sum is None:
            return None
        return (self._covariance_sum / self._observed_count).copy()

    def reset(self, session: str) -> None:
        """Clear all target history at a declared session boundary."""
        del session
        self._covariance_sum = None
        self._observed_count = 0

    def observe(self, x: NDArray[np.floating]) -> None:
        """Update the running target covariance using one unlabeled trial."""
        covariance = trial_covariance(x)
        if self._covariance_sum is None:
            self._covariance_sum = covariance.copy()
        else:
            if covariance.shape != self._covariance_sum.shape:
                raise ValueError("trial channel count changed within a session")
            self._covariance_sum += covariance
        self._observed_count += 1

    def transform(self, x: NDArray[np.floating]) -> FloatArray:
        """Align a trial from the current state without mutating that state."""
        trial = _validate_trial(x)
        reference = self.reference_covariance
        if reference is None:
            reference = self._fallback_reference
        if reference is None:
            return trial.copy()
        if reference.shape[0] != trial.shape[0]:
            raise ValueError("reference and trial channel counts differ")
        return inverse_sqrt_spd(reference, self._epsilon) @ trial

    def state_digest(self) -> str:
        """Hash every persistent adapter field relevant to future predictions."""
        payload = {
            "adapter": "RunningEuclideanAlignment:v1",
            "epsilon": self._epsilon,
            "fallback_reference": (
                None if self._fallback_reference is None else array_digest(self._fallback_reference)
            ),
            "observed_count": self._observed_count,
            "covariance_sum": (
                None if self._covariance_sum is None else array_digest(self._covariance_sum)
            ),
        }
        return sha256_bytes(canonical_json_bytes(payload))


# --- 2026-07-26 追加（T22）：标准逐被试 EA 白化，作为第二条臂，不替换全局白化 ---
#
# 现有 model.py 用的是「所有 source 被试混池成单一全局参考」白化所有 source 被试；
# 标准 EA 是每个被试用**自身**的平均协方差做参考。本节提供后者，不修改前者，
# 以便两条臂并列上报 —— 两者的差就是发现本身。


def subject_reference(feature_dir: Path, label_dir: Path, subject: int) -> tuple[FloatArray, int]:
    """Return one subject's own mean covariance over score-eligible trials.

    协方差估计量与 ``model._source_reference`` 完全相同（同一个 ``trial_covariance``），
    两条臂因此只差在「参考怎么聚合」，不差在「协方差怎么算」。
    """
    from mi_tta_audit.io import load_feature_stream, load_label_vault

    stream = load_feature_stream(Path(feature_dir) / f"sub-{subject:02d}.npz")
    vault = load_label_vault(Path(label_dir) / f"sub-{subject:02d}.npz")
    mask = np.asarray(vault.score_eligible, dtype=bool)
    trials = np.asarray(stream.x[mask], dtype=np.float64)
    if trials.shape[0] == 0:
        raise ValueError(f"subject {subject} has no artifact-free trials")
    covariance_sum: FloatArray | None = None
    for trial in trials:
        covariance = trial_covariance(trial)
        covariance_sum = (
            covariance.copy() if covariance_sum is None else covariance_sum + covariance
        )
    assert covariance_sum is not None  # trials 非空已在上面保证
    return covariance_sum / trials.shape[0], int(trials.shape[0])


def per_subject_whiten(
    feature_dir: Path, label_dir: Path, subject: int, epsilon: float = 1e-7
) -> FloatArray:
    """Whiten one subject's score-eligible trials with that subject's own reference."""
    from mi_tta_audit.io import load_feature_stream, load_label_vault

    stream = load_feature_stream(Path(feature_dir) / f"sub-{subject:02d}.npz")
    vault = load_label_vault(Path(label_dir) / f"sub-{subject:02d}.npz")
    mask = np.asarray(vault.score_eligible, dtype=bool)
    trials = np.asarray(stream.x[mask], dtype=np.float64)
    reference, _ = subject_reference(feature_dir, label_dir, subject)
    whitener = inverse_sqrt_spd(reference, epsilon=epsilon)
    return np.einsum("ij,tjk->tik", whitener, trials)
