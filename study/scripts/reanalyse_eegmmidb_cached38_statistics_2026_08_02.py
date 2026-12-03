"""Repair the cached-38 EEGMMIDB statistical evidence without rerunning models.

The archived 2026-07-27 result is immutable.  This script reads that exact JSON
snapshot by SHA-256, validates its complete 38-subject factorial grid, and writes a
new versioned statistical record.  The repair replaces an ambiguously labelled
``wilcoxon(method="auto")`` calculation and a tie-incorrect rank-biserial effect
size with an exact conditional sign-permutation calculation and average ranks.

This is a statistical repair, not a new model run, a power analysis, or an external
replication.  The cohort is the complete *local cache* available on 2026-07-27; it
must not be described as the official full PhysioNet cohort.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import os
import stat
import sys
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

BASE = Path(__file__).resolve().parents[1]
SOURCE_RESULT = BASE / "artifacts/metrics/replication_eegmmidb_full_2026-07-27.json"
SOURCE_RESULT_SHA256 = "d85f596e7bebc632e348666eeb13a2d58c854ab2f7d92d8026e9d3cab1d7b2e1"
DATASET_MANIFEST = BASE / "data/manifests/dataset_summary_eegmmidb_full_2026-07-27.json"
DATASET_MANIFEST_SHA256 = "4593076048f5b3f341e7364468d31a6a9c413aca43755ca39387a6ce2d59e58c"
ARCHIVED_STATS_SCRIPT = BASE / "scripts/detect_and_analyse_2026-07-27.py"
ARCHIVED_STATS_SCRIPT_SHA256 = (
    "4b417e6c121ff07ec6295f9f4e245336cdaa3bc7110a00513751326187ab21bf"
)
ARCHIVED_REPLICATION_SCRIPT = BASE / "scripts/replicate_eegmmidb_full_2026-07-27.py"
ARCHIVED_REPLICATION_SCRIPT_SHA256 = (
    "29376118de11e56f1f037b00a57b845b8de7a3f623010b3c19e1c83baa93219b"
)
PYPROJECT = BASE / "pyproject.toml"
PYPROJECT_SHA256 = "352225981c00594cb5a0a979b5ad8bdf37316a7f719f6f45307cfb483a07840b"
UV_LOCK = BASE / "uv.lock"
UV_LOCK_SHA256 = "895a69b7fae2df4134d5c41fb4a8d8b3ad90391132a8e792b40050e4ea79bbd6"
OUTPUT = (
    BASE
    / "artifacts/metrics/replication_eegmmidb_cached38_statistical_repair_2026-08-02.json"
)

SUBJECTS = tuple(range(1, 39))
IMAGERY_RUNS = (4, 8, 12)
PHYSICAL_SOURCE_SUBJECTS = tuple(range(1, 6)) + tuple(range(7, 40))
BACKBONES = ("mdm_lwf_riemann", "tangentspace_logreg")
PROTOCOLS = (
    "P0_source",
    "P1_strict_past_ea",
    "D1_current_sample_ea",
    "D2_current_batch",
    "D4_full_target",
    "D6_shuffled",
)
MAIN_PROTOCOLS = ("P0_source", "P1_strict_past_ea", "D1_current_sample_ea")
ARM_TO_OPERATOR = {
    "global": "ea_pooled",
    "per-subject": "ea_per_subject",
    "none": "no_alignment",
}
OPERATORS = tuple(ARM_TO_OPERATOR.values())
REFERENCE_SEMANTICS = {
    "P0_source": {
        "global": ("pooled_source", "pooled_source"),
        "per-subject": ("undefined_under_source_only", "pooled_source"),
        "none": ("identity", "pooled_source"),
    },
    "P1_strict_past_ea": {
        "global": ("pooled_source", "target_running"),
        "per-subject": ("target_running", "target_running"),
        "none": ("identity", "target_running"),
    },
    "D1_current_sample_ea": {
        "global": ("pooled_source", "target_running"),
        "per-subject": ("target_running", "target_running"),
        "none": ("identity", "target_running"),
    },
}

PAIRS: tuple[tuple[str, tuple[str, str], tuple[str, str]], ...] = (
    (
        "per-subject vs pooled (P1)",
        ("P1_strict_past_ea", "ea_per_subject"),
        ("P1_strict_past_ea", "ea_pooled"),
    ),
    (
        "per-subject vs pooled (D1)",
        ("D1_current_sample_ea", "ea_per_subject"),
        ("D1_current_sample_ea", "ea_pooled"),
    ),
    (
        "per-subject vs no-alignment (P1)",
        ("P1_strict_past_ea", "ea_per_subject"),
        ("P1_strict_past_ea", "no_alignment"),
    ),
    (
        "D1 vs P1 (per-subject arm; protocol optimism)",
        ("D1_current_sample_ea", "ea_per_subject"),
        ("P1_strict_past_ea", "ea_per_subject"),
    ),
    (
        "D4 full-target vs P1 (per-subject arm; transductive optimism)",
        ("D4_full_target", "ea_per_subject"),
        ("P1_strict_past_ea", "ea_per_subject"),
    ),
    (
        "D6 shuffled vs P1 (per-subject arm; order optimism)",
        ("D6_shuffled", "ea_per_subject"),
        ("P1_strict_past_ea", "ea_per_subject"),
    ),
    (
        "D2 current-batch vs P1 (per-subject arm; batch transduction)",
        ("D2_current_batch", "ea_per_subject"),
        ("P1_strict_past_ea", "ea_per_subject"),
    ),
)

MEDIAN_BOOTSTRAP_SEED = 20260727
DETECTOR_BOOTSTRAP_SEED = 20260802
BOOTSTRAP_REPS = 10_000

FloatArray = NDArray[np.float64]
RowKey = tuple[str, str, str, int]
EXACT_SCORE_FIELD = "_statistical_repair_exact_balanced_accuracy"


@dataclass(frozen=True)
class ManifestEvidence:
    """Validated physical-cohort facts needed to reconstruct exact scores."""

    n_source_files: int
    subject_class_counts: dict[int, tuple[int, int]]
    physical_source_subjects: tuple[int, ...]


def _duplicate_key_guard(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_regular_file(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise ValueError(f"cannot open regular file {path}: {error}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"not a regular file: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
        identity_before = (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        )
        identity_after = (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        )
        if identity_before != identity_after:
            raise ValueError(f"file changed while reading: {path}")
        payload = b"".join(chunks)
        if len(payload) != before.st_size:
            raise ValueError(f"short read for {path}")
        return payload
    finally:
        os.close(descriptor)


def load_pinned_json(path: Path, *, expected_sha256: str) -> dict[str, Any]:
    """Load one regular-file JSON snapshot and reject hash drift or duplicate keys."""
    if len(expected_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in expected_sha256
    ):
        raise ValueError("expected SHA-256 must be 64 lowercase hexadecimal characters")
    payload = _read_regular_file(path)
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual_sha256}"
        )
    try:
        parsed = json.loads(payload, object_pairs_hook=_duplicate_key_guard)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid JSON in {path}: {error}") from error
    if not isinstance(parsed, dict):
        raise ValueError(f"top-level JSON value must be an object: {path}")
    return parsed


def _validated_deltas(values: Iterable[float]) -> FloatArray:
    deltas = np.asarray(tuple(values), dtype=np.float64)
    if deltas.ndim != 1 or deltas.size == 0:
        raise ValueError("paired deltas must be a non-empty one-dimensional vector")
    if not np.all(np.isfinite(deltas)):
        raise ValueError("paired deltas must all be finite")
    return deltas


def _float_fractions(values: Iterable[float]) -> tuple[Fraction, ...]:
    deltas = _validated_deltas(values)
    return tuple(Fraction.from_float(float(value)) for value in deltas)


def _average_ranks_twice_exact(nonzero: tuple[Fraction, ...]) -> NDArray[np.int64]:
    """Return twice-average ranks while comparing absolute values exactly."""
    order = sorted(range(len(nonzero)), key=lambda index: abs(nonzero[index]))
    doubled = np.empty(len(nonzero), dtype=np.int64)
    start = 0
    while start < len(order):
        end = start + 1
        absolute = abs(nonzero[order[start]])
        while end < len(order) and abs(nonzero[order[end]]) == absolute:
            end += 1
        # One-based ranks are start+1 through end; twice their mean is start+1+end.
        doubled_rank = start + 1 + end
        for position in range(start, end):
            doubled[order[position]] = doubled_rank
        start = end
    return doubled


def _subset_sum_counts(ranks_twice: NDArray[np.int64]) -> list[int]:
    total = int(ranks_twice.sum())
    counts = [0] * (total + 1)
    counts[0] = 1
    reachable = 0
    for raw_rank in ranks_twice:
        rank = int(raw_rank)
        for subtotal in range(reachable, -1, -1):
            counts[subtotal + rank] += counts[subtotal]
        reachable += rank
    return counts


def _exact_signed_rank_fractions(deltas: tuple[Fraction, ...]) -> dict[str, Any]:
    nonzero = tuple(delta for delta in deltas if delta != 0)
    n_zero = len(deltas) - len(nonzero)
    if not nonzero:
        return {
            "method": "exact_conditional_sign_permutation_dp",
            "alternative": "two-sided",
            "zero_method": "wilcox_drop_exact_zeros",
            "test_statistic": 0.0,
            "positive_rank_sum": 0.0,
            "negative_rank_sum": 0.0,
            "p_value": 1.0,
            "n_nonzero_differences": 0,
            "n_zero_differences": n_zero,
            "n_absolute_tie_excess": 0,
            "n_sign_assignments": 1,
        }

    ranks_twice = _average_ranks_twice_exact(nonzero)
    positive_twice = sum(
        int(rank) for rank, delta in zip(ranks_twice, nonzero, strict=True) if delta > 0
    )
    negative_twice = sum(
        int(rank) for rank, delta in zip(ranks_twice, nonzero, strict=True) if delta < 0
    )
    observed_twice = min(positive_twice, negative_twice)
    total_twice = positive_twice + negative_twice
    counts = _subset_sum_counts(ranks_twice)
    extreme_count = sum(
        count
        for positive_sum, count in enumerate(counts)
        if min(positive_sum, total_twice - positive_sum) <= observed_twice
    )
    n_assignments = 1 << len(nonzero)
    p_value = min(1.0, extreme_count / n_assignments)
    n_unique_absolute = len({abs(delta) for delta in nonzero})
    return {
        "method": "exact_conditional_sign_permutation_dp",
        "alternative": "two-sided",
        "zero_method": "wilcox_drop_exact_zeros",
        "test_statistic": observed_twice / 2.0,
        "positive_rank_sum": positive_twice / 2.0,
        "negative_rank_sum": negative_twice / 2.0,
        "p_value": float(p_value),
        "n_nonzero_differences": len(nonzero),
        "n_zero_differences": n_zero,
        "n_absolute_tie_excess": len(nonzero) - n_unique_absolute,
        "n_sign_assignments": n_assignments,
    }


def exact_signed_rank_test(values: Iterable[float]) -> dict[str, Any]:
    """Return an exact two-sided signed-rank test conditional on absolute ranks.

    Exact zeros are removed (Wilcox convention).  Absolute ties receive average
    ranks.  Dynamic programming enumerates the full conditional sign distribution,
    so no Monte Carlo uncertainty or asymptotic approximation is introduced.
    """
    return _exact_signed_rank_fractions(_float_fractions(values))


def _rank_biserial_fractions(deltas: tuple[Fraction, ...]) -> float:
    nonzero = tuple(delta for delta in deltas if delta != 0)
    if not nonzero:
        return 0.0
    ranks_twice = _average_ranks_twice_exact(nonzero)
    positive = sum(
        int(rank) for rank, delta in zip(ranks_twice, nonzero, strict=True) if delta > 0
    )
    negative = sum(
        int(rank) for rank, delta in zip(ranks_twice, nonzero, strict=True) if delta < 0
    )
    return (positive - negative) / (positive + negative)


def rank_biserial_average(values: Iterable[float]) -> float:
    """Compute paired rank-biserial correlation using average absolute-tie ranks."""
    return _rank_biserial_fractions(_float_fractions(values))


def _bootstrap_median_ci(values: FloatArray) -> list[float]:
    rng = np.random.default_rng(MEDIAN_BOOTSTRAP_SEED)
    samples = rng.choice(values, size=(BOOTSTRAP_REPS, values.size), replace=True)
    medians = np.median(samples, axis=1)
    low, high = np.percentile(medians, (2.5, 97.5))
    return [float(low), float(high)]


def _require_dict(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _require_list(value: Any, *, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return value


def _validate_manifest(manifest: dict[str, Any]) -> ManifestEvidence:
    if manifest.get("dataset") != "EEGMMIDB-PhysionetMI-LR":
        raise ValueError("unexpected cached dataset identity")
    if manifest.get("cohort") != "full":
        raise ValueError("archived local manifest cohort tag changed")
    if manifest.get("n_subjects") != len(SUBJECTS):
        raise ValueError("cached dataset manifest does not contain 38 subjects")
    if manifest.get("n_complete_subjects_on_disk") != len(SUBJECTS):
        raise ValueError("cached complete-subject count changed")
    if manifest.get("imagery_runs") != list(IMAGERY_RUNS):
        raise ValueError("cached dataset imagery runs are not exactly [4, 8, 12]")
    selected = _require_list(
        manifest.get("selected_source_subjects"), label="selected_source_subjects"
    )
    complete = _require_list(
        manifest.get("complete_subjects_on_disk"), label="complete_subjects_on_disk"
    )
    if selected != list(PHYSICAL_SOURCE_SUBJECTS) or complete != selected:
        raise ValueError("cached physical source-subject mapping changed")
    per_subject = _require_list(manifest.get("per_subject"), label="per_subject")
    if len(per_subject) != len(SUBJECTS):
        raise ValueError("cached manifest per-subject records are incomplete")
    n_source_files = 0
    all_file_digests: set[str] = set()
    subject_class_counts: dict[int, tuple[int, int]] = {}
    for expected_id, raw_record in zip(SUBJECTS, per_subject, strict=True):
        record = _require_dict(raw_record, label=f"per_subject[{expected_id}]")
        source_subject = selected[expected_id - 1]
        if (
            record.get("new_id") != expected_id
            or record.get("source_subject") != source_subject
            or record.get("n_trials") != 45
            or record.get("n_channels") != 22
            or record.get("shape") != [45, 22, 480]
        ):
            raise ValueError(f"unexpected cached subject record for new_id={expected_id}")
        class_counts = _require_list(
            record.get("class_counts"), label=f"per_subject[{expected_id}].class_counts"
        )
        if (
            len(class_counts) != 2
            or any(type(count) is not int or count <= 0 for count in class_counts)
            or sum(class_counts) != 45
        ):
            raise ValueError(f"invalid cached class counts for new_id={expected_id}")
        subject_class_counts[expected_id] = (int(class_counts[0]), int(class_counts[1]))
        files = _require_dict(
            record.get("files_sha256"),
            label=f"per_subject[{expected_id}].files_sha256",
        )
        expected_files = {
            f"S{source_subject:03d}R{run:02d}.edf" for run in IMAGERY_RUNS
        }
        if files.keys() != expected_files:
            raise ValueError(
                f"cached source-file closure changed for new_id={expected_id}"
            )
        if any(
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            for digest in files.values()
        ):
            raise ValueError(f"invalid source-file SHA-256 for new_id={expected_id}")
        all_file_digests.update(str(digest) for digest in files.values())
        n_source_files += len(files)
    expected_total = len(SUBJECTS) * len(IMAGERY_RUNS)
    if n_source_files != expected_total:
        raise ValueError(
            f"cached source-file closure is {n_source_files}, expected {expected_total}"
        )
    if len(all_file_digests) != expected_total:
        raise ValueError("cached source-file digests are not one-to-one with physical files")
    return ManifestEvidence(
        n_source_files=n_source_files,
        subject_class_counts=subject_class_counts,
        physical_source_subjects=PHYSICAL_SOURCE_SUBJECTS,
    )


def _unit_interval_number(value: Any, *, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{label} must be numeric")
    number = float(value)
    if not np.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{label} is outside [0, 1]")
    return number


def _validate_metric_row(
    raw_row: Any, *, subject_class_counts: dict[int, tuple[int, int]]
) -> tuple[RowKey, dict[str, Any]]:
    row = _require_dict(raw_row, label="row")
    backbone = row.get("backbone")
    protocol = row.get("protocol")
    operator = row.get("operator")
    subject = row.get("outer_target")
    arm = row.get("alignment_arm")
    if backbone not in BACKBONES or protocol not in PROTOCOLS:
        raise ValueError("row has an unexpected backbone or protocol")
    if operator not in OPERATORS or ARM_TO_OPERATOR.get(str(arm)) != operator:
        raise ValueError("row alignment arm/operator mapping is inconsistent")
    if type(subject) is not int or subject not in SUBJECTS:
        raise ValueError("row has an unexpected outer-target subject")
    if row.get("dataset") != "eegmmidb_full":
        raise ValueError("row legacy dataset identifier changed")
    metrics = _require_dict(row.get("metrics"), label="row.metrics")
    score = _unit_interval_number(
        metrics.get("balanced_accuracy"), label="balanced accuracy"
    )
    recall_c0 = _unit_interval_number(metrics.get("recall_c0"), label="recall_c0")
    recall_c1 = _unit_interval_number(metrics.get("recall_c1"), label="recall_c1")
    if not np.isclose(
        score, (recall_c0 + recall_c1) / 2.0, rtol=0.0, atol=1e-12
    ):
        raise ValueError("balanced accuracy is inconsistent with per-class recall")
    n_class0, n_class1 = subject_class_counts[int(subject)]
    correct_class0 = round(recall_c0 * n_class0)
    correct_class1 = round(recall_c1 * n_class1)
    exact_recall_c0 = Fraction(correct_class0, n_class0)
    exact_recall_c1 = Fraction(correct_class1, n_class1)
    if (
        not 0 <= correct_class0 <= n_class0
        or not 0 <= correct_class1 <= n_class1
        or not np.isclose(recall_c0, float(exact_recall_c0), rtol=0.0, atol=1e-12)
        or not np.isclose(recall_c1, float(exact_recall_c1), rtol=0.0, atol=1e-12)
    ):
        raise ValueError("per-class recall is not backed by an integer trial count")
    exact_score = (exact_recall_c0 + exact_recall_c1) / 2
    if not np.isclose(score, float(exact_score), rtol=0.0, atol=1e-12):
        raise ValueError("balanced accuracy disagrees with exact trial-count reconstruction")
    distinct_predictions = _require_list(
        metrics.get("distinct_predictions"), label="metrics.distinct_predictions"
    )
    if (
        not distinct_predictions
        or len(distinct_predictions) != len(set(distinct_predictions))
        or any(
            type(prediction) is not int or prediction not in (0, 1)
            for prediction in distinct_predictions
        )
    ):
        raise ValueError("distinct predictions must be a unique non-empty subset of {0, 1}")
    predicted_class0 = correct_class0 + (n_class1 - correct_class1)
    predicted_class1 = (n_class0 - correct_class0) + correct_class1
    expected_distinct_predictions = [
        prediction
        for prediction, count in enumerate((predicted_class0, predicted_class1))
        if count > 0
    ]
    if distinct_predictions != expected_distinct_predictions:
        raise ValueError("distinct predictions are inconsistent with confusion counts")
    if type(metrics.get("is_degenerate")) is not bool:
        raise ValueError("degenerate flag must be Boolean")
    expected_degenerate = len(distinct_predictions) < 2 or min(recall_c0, recall_c1) < 0.10
    if metrics["is_degenerate"] is not expected_degenerate:
        raise ValueError("degenerate flag is inconsistent with the frozen rule")
    if metrics.get("n_scored") != 45:
        raise ValueError("each cached subject must have 45 scored trials")
    if protocol in MAIN_PROTOCOLS:
        symbolic = _require_dict(
            row.get("reference_mismatch_symbolic"),
            label="row.reference_mismatch_symbolic",
        )
        if type(symbolic.get("triggered")) is not bool:
            raise ValueError("symbolic detector trigger must be Boolean")
        detail = _require_dict(
            symbolic.get("detail"), label="row.reference_mismatch_symbolic.detail"
        )
        if (
            type(detail.get("expected_same")) is not bool
            or type(detail.get("digests_equal")) is not bool
        ):
            raise ValueError("symbolic detector equality fields must be Boolean")
        expected_trigger = bool(detail["expected_same"] != detail["digests_equal"])
        if symbolic["triggered"] is not expected_trigger:
            raise ValueError("symbolic detector trigger is inconsistent with its evidence")
        arm_name = str(arm)
        if detail.get("expected_same") is not True or detail.get("train_arm") != arm_name:
            raise ValueError("symbolic detector arm semantics changed")
        expected_train, expected_predict = REFERENCE_SEMANTICS[str(protocol)][arm_name]
        if (
            detail.get("train_reference_digest") != expected_train
            or detail.get("predict_reference_digest") != expected_predict
        ):
            raise ValueError("symbolic detector protocol semantics changed")
    validated_row = dict(row)
    validated_row[EXACT_SCORE_FIELD] = exact_score
    return (
        (str(backbone), str(protocol), str(operator), int(subject)),
        validated_row,
    )


def _index_complete_grid(
    source: dict[str, Any], *, subject_class_counts: dict[int, tuple[int, int]]
) -> dict[RowKey, dict[str, Any]]:
    if source.get("n_subjects") != len(SUBJECTS):
        raise ValueError("archived result does not report 38 subjects")
    if source.get("subjects_renumbered") != list(SUBJECTS):
        raise ValueError("archived subject order or identity changed")
    rows = _require_list(source.get("rows"), label="rows")
    expected_count = len(BACKBONES) * len(PROTOCOLS) * len(OPERATORS) * len(SUBJECTS)
    if len(rows) != expected_count:
        raise ValueError(f"expected {expected_count} grid rows, got {len(rows)}")
    indexed: dict[RowKey, dict[str, Any]] = {}
    for raw_row in rows:
        key, row = _validate_metric_row(
            raw_row, subject_class_counts=subject_class_counts
        )
        if key in indexed:
            raise ValueError(f"duplicate factorial grid cell: {key}")
        indexed[key] = row
    expected_keys = {
        (backbone, protocol, operator, subject)
        for backbone in BACKBONES
        for protocol in PROTOCOLS
        for operator in OPERATORS
        for subject in SUBJECTS
    }
    missing = expected_keys - indexed.keys()
    extra = indexed.keys() - expected_keys
    if missing or extra:
        raise ValueError(
            f"factorial grid closure failed: missing={len(missing)}, extra={len(extra)}"
        )
    return indexed


def _score_vector(
    indexed: dict[RowKey, dict[str, Any]], backbone: str, protocol: str, operator: str
) -> FloatArray:
    return np.asarray(
        [
            float(indexed[(backbone, protocol, operator, subject)][EXACT_SCORE_FIELD])
            for subject in SUBJECTS
        ],
        dtype=np.float64,
    )


def _score_fraction_vector(
    indexed: dict[RowKey, dict[str, Any]], backbone: str, protocol: str, operator: str
) -> tuple[Fraction, ...]:
    scores: list[Fraction] = []
    for subject in SUBJECTS:
        score = indexed[(backbone, protocol, operator, subject)].get(EXACT_SCORE_FIELD)
        if not isinstance(score, Fraction):
            raise ValueError("validated grid row is missing its exact balanced accuracy")
        scores.append(score)
    return tuple(scores)


def _normalise_pair_contract(
    raw_pairs: Any,
) -> tuple[tuple[str, tuple[str, str], tuple[str, str]], ...]:
    if not isinstance(raw_pairs, (list, tuple)) or len(raw_pairs) != 7:
        raise ValueError("archived paired-test operand contract must contain seven pairs")
    normalised: list[tuple[str, tuple[str, str], tuple[str, str]]] = []
    for raw_pair in raw_pairs:
        if not isinstance(raw_pair, (list, tuple)) or len(raw_pair) != 3:
            raise ValueError("archived paired-test operand contract has an invalid pair")
        name, raw_left, raw_right = raw_pair
        if (
            not isinstance(name, str)
            or not isinstance(raw_left, (list, tuple))
            or not isinstance(raw_right, (list, tuple))
            or len(raw_left) != 2
            or len(raw_right) != 2
            or any(not isinstance(value, str) for value in (*raw_left, *raw_right))
        ):
            raise ValueError("archived paired-test operand contract has invalid operands")
        normalised.append(
            (name, (raw_left[0], raw_left[1]), (raw_right[0], raw_right[1]))
        )
    return tuple(normalised)


def _verify_archived_pair_contract() -> str:
    """Bind labels, operands, subtraction direction, and alternative to pinned code."""
    payload = _read_regular_file(ARCHIVED_STATS_SCRIPT)
    if hashlib.sha256(payload).hexdigest() != ARCHIVED_STATS_SCRIPT_SHA256:
        raise ValueError("archived statistics script drifted before contract extraction")
    try:
        tree = ast.parse(payload, filename=str(ARCHIVED_STATS_SCRIPT))
    except (SyntaxError, UnicodeDecodeError) as error:
        raise ValueError("cannot parse pinned archived statistics script") from error

    pair_literals: list[Any] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if any(isinstance(target, ast.Name) and target.id == "pairs" for target in node.targets):
            try:
                pair_literals.append(ast.literal_eval(node.value))
            except (ValueError, TypeError) as error:
                raise ValueError("archived paired-test operands are not literal") from error
    if len(pair_literals) != 1:
        raise ValueError("expected one archived paired-test operand contract")
    archived_pairs = _normalise_pair_contract(pair_literals[0])
    if archived_pairs != PAIRS:
        raise ValueError("archived paired-test operand contract disagrees with repair code")

    paired_functions = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "paired_test"
    ]
    if len(paired_functions) != 1:
        raise ValueError("expected one archived paired_test implementation")
    paired_function = paired_functions[0]
    left_minus_right = False
    two_sided = False
    for node in ast.walk(paired_function):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "deltas"
            for target in node.targets
        ):
            value = node.value
            if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Sub):
                left_names = {
                    child.id for child in ast.walk(value.left) if isinstance(child, ast.Name)
                }
                right_names = {
                    child.id for child in ast.walk(value.right) if isinstance(child, ast.Name)
                }
                left_minus_right = "a" in left_names and "b" in right_names
        if isinstance(node, ast.Call):
            function_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else ""
            )
            if function_name == "wilcoxon":
                two_sided = any(
                    keyword.arg == "alternative"
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value == "two-sided"
                    for keyword in node.keywords
                )
    if not left_minus_right or not two_sided:
        raise ValueError("archived paired-test direction or alternative changed")
    canonical = {
        "alternative": "two-sided",
        "direction": "left_minus_right",
        "pairs": archived_pairs,
        "source_sha256": ARCHIVED_STATS_SCRIPT_SHA256,
    }
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _archived_test_index(source: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    archived_rows = _require_list(
        source.get("paired_tests_holm_corrected"), label="paired_tests_holm_corrected"
    )
    if len(archived_rows) != len(BACKBONES) * len(PAIRS):
        raise ValueError("archived paired-test family is not the frozen family of 14")
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for raw_row in archived_rows:
        row = _require_dict(raw_row, label="archived paired test")
        key = (str(row.get("backbone")), str(row.get("comparison")))
        if key in indexed:
            raise ValueError(f"duplicate archived paired test: {key}")
        indexed[key] = row
    expected = {(backbone, pair[0]) for backbone in BACKBONES for pair in PAIRS}
    if indexed.keys() != expected:
        raise ValueError("archived paired-test labels changed")
    return indexed


def _paired_test(
    *,
    backbone: str,
    name: str,
    left_operand: tuple[str, str],
    right_operand: tuple[str, str],
    left: tuple[Fraction, ...],
    right: tuple[Fraction, ...],
    archived: dict[str, Any],
) -> dict[str, Any]:
    if len(left) != len(SUBJECTS) or len(right) != len(SUBJECTS):
        raise ValueError("paired exact-score vectors do not contain 38 subjects")
    deltas = tuple(
        left_value - right_value
        for left_value, right_value in zip(left, right, strict=True)
    )
    delta_floats = np.asarray([float(delta) for delta in deltas], dtype=np.float64)
    sorted_deltas = sorted(deltas)
    midpoint = len(sorted_deltas) // 2
    median_delta = (sorted_deltas[midpoint - 1] + sorted_deltas[midpoint]) / 2
    mean_delta = sum(deltas, start=Fraction(0, 1)) / len(deltas)
    exact = _exact_signed_rank_fractions(deltas)
    subject_rows = [
        {
            "subject": subject,
            "left_balanced_accuracy": float(left[index]),
            "right_balanced_accuracy": float(right[index]),
            "delta": float(deltas[index]),
            "left_exact_fraction": str(left[index]),
            "right_exact_fraction": str(right[index]),
            "delta_exact_fraction": str(deltas[index]),
        }
        for index, subject in enumerate(SUBJECTS)
    ]
    return {
        "backbone": backbone,
        "comparison": name,
        "left_operand": list(left_operand),
        "right_operand": list(right_operand),
        "n_subjects": len(SUBJECTS),
        "median_delta": float(median_delta),
        "median_delta_exact_fraction": str(median_delta),
        "mean_delta": float(mean_delta),
        "mean_delta_exact_fraction": str(mean_delta),
        "bootstrap_median_ci95": _bootstrap_median_ci(delta_floats),
        "rank_biserial": _rank_biserial_fractions(deltas),
        "n_positive_differences": sum(delta > 0 for delta in deltas),
        "n_negative_differences": sum(delta < 0 for delta in deltas),
        "worst_subject_delta": float(min(deltas)),
        "best_subject_delta": float(max(deltas)),
        **exact,
        "archived_calculation": {
            "wilcoxon_method_requested": "auto (despite archived prose saying exact)",
            "wilcoxon_p_value": float(archived["wilcoxon_p"]),
            "holm_adjusted_p": float(archived["holm_adjusted_p"]),
            "rank_biserial_without_average_tie_ranks": float(archived["rank_biserial"]),
        },
        "subject_level_values": subject_rows,
    }


def _holm_adjust(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    order = sorted(range(len(rows)), key=lambda index: float(rows[index]["p_value"]))
    previous = 0.0
    family_size = len(rows)
    for rank, index in enumerate(order):
        adjusted = min(1.0, (family_size - rank) * float(rows[index]["p_value"]))
        adjusted = max(previous, adjusted)
        previous = adjusted
        rows[index]["holm_adjusted_p"] = float(adjusted)
        rows[index]["holm_significant_at_0.05"] = bool(adjusted < 0.05)
    return rows


def _paired_tests(
    source: dict[str, Any], indexed: dict[RowKey, dict[str, Any]]
) -> list[dict[str, Any]]:
    archived = _archived_test_index(source)
    results: list[dict[str, Any]] = []
    for backbone in BACKBONES:
        for name, left_key, right_key in PAIRS:
            left = _score_fraction_vector(indexed, backbone, left_key[0], left_key[1])
            right = _score_fraction_vector(indexed, backbone, right_key[0], right_key[1])
            results.append(
                _paired_test(
                    backbone=backbone,
                    name=name,
                    left_operand=left_key,
                    right_operand=right_key,
                    left=left,
                    right=right,
                    archived=archived[(backbone, name)],
                )
            )
    return _holm_adjust(results)


def _fraction_field(record: dict[str, Any], field: str) -> Fraction:
    raw = record.get(field)
    if not isinstance(raw, str):
        raise ValueError(f"paired-test {field} must be a canonical fraction string")
    try:
        parsed = Fraction(raw)
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(f"paired-test {field} is not a valid fraction") from error
    if str(parsed) != raw:
        raise ValueError(f"paired-test {field} is not canonical")
    return parsed


def _numeric_matches(actual: Any, expected: float | int) -> bool:
    return bool(
        isinstance(actual, (int, float))
        and not isinstance(actual, bool)
        and np.isfinite(float(actual))
        and np.isclose(float(actual), float(expected), rtol=0.0, atol=1e-15)
    )


def _validate_paired_test_family(
    rows: list[dict[str, Any]], indexed: dict[RowKey, dict[str, Any]]
) -> None:
    """Validate the frozen 14-test structure without conditioning on its outcome."""
    expected = {
        (backbone, name, left, right, "two-sided")
        for backbone in BACKBONES
        for name, left, right in PAIRS
    }
    observed: set[
        tuple[str, str, tuple[str, str], tuple[str, str], str]
    ] = set()
    for row in rows:
        left = tuple(row.get("left_operand", ()))
        right = tuple(row.get("right_operand", ()))
        if len(left) != 2 or len(right) != 2:
            raise ValueError("paired-test result is missing its exact operands")
        backbone = str(row.get("backbone"))
        left_operand = (str(left[0]), str(left[1]))
        right_operand = (str(right[0]), str(right[1]))
        key = (
            backbone,
            str(row.get("comparison")),
            left_operand,
            right_operand,
            str(row.get("alternative")),
        )
        if key in observed:
            raise ValueError(f"duplicate paired-test contract row: {key}")
        observed.add(key)
        subject_rows = _require_list(
            row.get("subject_level_values"), label="subject_level_values"
        )
        if [
            _require_dict(record, label="subject_level_value").get("subject")
            for record in subject_rows
        ] != list(SUBJECTS):
            raise ValueError("paired-test subject IDs are incomplete or reordered")
        expected_left = _score_fraction_vector(
            indexed, backbone, left_operand[0], left_operand[1]
        )
        expected_right = _score_fraction_vector(
            indexed, backbone, right_operand[0], right_operand[1]
        )
        expected_deltas = tuple(
            left_value - right_value
            for left_value, right_value in zip(
                expected_left, expected_right, strict=True
            )
        )
        for index, raw_subject_row in enumerate(subject_rows):
            subject_row = _require_dict(
                raw_subject_row, label="subject_level_value"
            )
            exact_left = _fraction_field(subject_row, "left_exact_fraction")
            exact_right = _fraction_field(subject_row, "right_exact_fraction")
            exact_delta = _fraction_field(subject_row, "delta_exact_fraction")
            if (
                exact_left != expected_left[index]
                or exact_right != expected_right[index]
                or exact_delta != expected_deltas[index]
                or exact_delta != exact_left - exact_right
            ):
                raise ValueError("paired-test subject values disagree with declared operands")
            for field, expected_value in (
                ("left_balanced_accuracy", exact_left),
                ("right_balanced_accuracy", exact_right),
                ("delta", exact_delta),
            ):
                if not _numeric_matches(subject_row.get(field), float(expected_value)):
                    raise ValueError(f"paired-test subject {field} disagrees with exact value")

        expected_raw = _exact_signed_rank_fractions(expected_deltas)
        for field, expected_value in expected_raw.items():
            actual = row.get(field)
            matches = (
                _numeric_matches(actual, expected_value)
                if isinstance(expected_value, float)
                else actual == expected_value
            )
            if not matches:
                raise ValueError(f"paired-test raw statistic {field} disagrees with deltas")
        expected_effect = _rank_biserial_fractions(expected_deltas)
        if not _numeric_matches(row.get("rank_biserial"), expected_effect):
            raise ValueError("paired-test raw statistic rank_biserial disagrees with deltas")
        expected_positive = sum(delta > 0 for delta in expected_deltas)
        expected_negative = sum(delta < 0 for delta in expected_deltas)
        if (
            row.get("n_positive_differences") != expected_positive
            or row.get("n_negative_differences") != expected_negative
            or row.get("n_subjects") != len(SUBJECTS)
        ):
            raise ValueError("paired-test sign counts disagree with exact deltas")

        sorted_deltas = sorted(expected_deltas)
        midpoint = len(sorted_deltas) // 2
        expected_median = (
            sorted_deltas[midpoint - 1] + sorted_deltas[midpoint]
        ) / 2
        expected_mean = sum(expected_deltas, start=Fraction(0, 1)) / len(
            expected_deltas
        )
        if (
            _fraction_field(row, "median_delta_exact_fraction") != expected_median
            or _fraction_field(row, "mean_delta_exact_fraction") != expected_mean
            or not _numeric_matches(row.get("median_delta"), float(expected_median))
            or not _numeric_matches(row.get("mean_delta"), float(expected_mean))
            or not _numeric_matches(
                row.get("worst_subject_delta"), float(min(expected_deltas))
            )
            or not _numeric_matches(
                row.get("best_subject_delta"), float(max(expected_deltas))
            )
        ):
            raise ValueError("paired-test descriptive statistics disagree with exact deltas")
        expected_bootstrap = _bootstrap_median_ci(
            np.asarray([float(delta) for delta in expected_deltas], dtype=np.float64)
        )
        actual_bootstrap = row.get("bootstrap_median_ci95")
        if (
            not isinstance(actual_bootstrap, list)
            or len(actual_bootstrap) != 2
            or any(
                not isinstance(value, (int, float)) or isinstance(value, bool)
                for value in actual_bootstrap
            )
            or not np.allclose(
                actual_bootstrap, expected_bootstrap, rtol=0.0, atol=1e-15
            )
        ):
            raise ValueError("paired-test bootstrap interval disagrees with exact deltas")

        adjusted = row.get("holm_adjusted_p")
        if (
            not isinstance(adjusted, (int, float))
            or isinstance(adjusted, bool)
            or not np.isfinite(float(adjusted))
            or not 0.0 <= float(adjusted) <= 1.0
        ):
            raise ValueError("paired-test holm_adjusted_p is outside [0, 1]")
        if type(row.get("holm_significant_at_0.05")) is not bool:
            raise ValueError("paired-test Holm significance flag must be Boolean")
    if observed != expected or len(rows) != len(expected):
        raise ValueError("paired-test family differs from the frozen 14-test contract")

    oracle = _holm_adjust([{"p_value": float(row["p_value"])} for row in rows])
    for row, expected_row in zip(rows, oracle, strict=True):
        if not np.isclose(
            float(row["holm_adjusted_p"]),
            float(expected_row["holm_adjusted_p"]),
            rtol=0.0,
            atol=1e-15,
        ) or row.get("holm_significant_at_0.05") is not expected_row.get(
            "holm_significant_at_0.05"
        ):
            raise ValueError("paired-test Holm adjustment is inconsistent with raw p-values")


def _descriptive_summary(indexed: dict[RowKey, dict[str, Any]]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for backbone in BACKBONES:
        for protocol in PROTOCOLS:
            row: dict[str, Any] = {"backbone": backbone, "protocol": protocol}
            for operator in OPERATORS:
                values = _score_vector(indexed, backbone, protocol, operator)
                n_degenerate = sum(
                    bool(
                        indexed[(backbone, protocol, operator, subject)]["metrics"][
                            "is_degenerate"
                        ]
                    )
                    for subject in SUBJECTS
                )
                row[operator] = {
                    "median_balanced_accuracy": float(np.median(values)),
                    "n_subjects": len(SUBJECTS),
                    "n_degenerate": int(n_degenerate),
                }
            operators_by_median: dict[float, list[str]] = {}
            for operator in OPERATORS:
                median = float(row[operator]["median_balanced_accuracy"])
                operators_by_median.setdefault(median, []).append(operator)
            tie_groups = [
                operators_by_median[median]
                for median in sorted(operators_by_median, reverse=True)
            ]
            row["ranking_is_partial_order"] = True
            row["ranking_has_ties"] = any(len(group) > 1 for group in tie_groups)
            row["ranking_tie_groups_best_first"] = tie_groups
            summary.append(row)
    return summary


def _detector_bucket(row: dict[str, Any]) -> str:
    symbolic = _require_dict(
        row.get("reference_mismatch_symbolic"), label="reference_mismatch_symbolic"
    )
    metrics = _require_dict(row.get("metrics"), label="metrics")
    triggered = bool(symbolic["triggered"])
    degenerate = bool(metrics["is_degenerate"])
    if triggered and degenerate:
        return "tp"
    if triggered:
        return "fp"
    if degenerate:
        return "fn"
    return "tn"


def _validate_archived_detector_contingency(
    source: dict[str, Any], indexed: dict[RowKey, dict[str, Any]]
) -> None:
    archived = _require_dict(
        source.get("reference_mismatch_contingency"),
        label="reference_mismatch_contingency",
    )
    if archived.keys() != {"tp", "fp", "fn", "tn", "n", "sensitivity", "specificity"}:
        raise ValueError("archived detector contingency schema changed")
    counts = {bucket: 0 for bucket in ("tp", "fp", "fn", "tn")}
    for subject in SUBJECTS:
        for backbone in BACKBONES:
            for protocol in MAIN_PROTOCOLS:
                for operator in OPERATORS:
                    counts[_detector_bucket(indexed[(backbone, protocol, operator, subject)])] += 1
    tp, fp, fn, tn = (counts[bucket] for bucket in ("tp", "fp", "fn", "tn"))
    expected = {
        **counts,
        "n": tp + fp + fn + tn,
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
    }
    if any(
        type(archived[key]) is not type(value)
        or (
            isinstance(value, float)
            and not np.isclose(float(archived[key]), value, rtol=0.0, atol=1e-15)
        )
        or (not isinstance(value, float) and archived[key] != value)
        for key, value in expected.items()
    ):
        raise ValueError("archived detector contingency disagrees with reconstructed grid")


def _safe_ratio(numerator: NDArray[np.int64], denominator: NDArray[np.int64]) -> FloatArray:
    if np.any(denominator == 0):
        raise ValueError("cluster bootstrap produced an undefined detector rate")
    return np.asarray(numerator / denominator, dtype=np.float64)


def _detector_summary(indexed: dict[RowKey, dict[str, Any]]) -> dict[str, Any]:
    bucket_order = ("tp", "fp", "fn", "tn")
    per_subject = np.zeros((len(SUBJECTS), len(bucket_order)), dtype=np.int64)
    for subject_index, subject in enumerate(SUBJECTS):
        for backbone in BACKBONES:
            for protocol in MAIN_PROTOCOLS:
                for operator in OPERATORS:
                    row = indexed[(backbone, protocol, operator, subject)]
                    bucket = _detector_bucket(row)
                    per_subject[subject_index, bucket_order.index(bucket)] += 1
    point = per_subject.sum(axis=0)
    tp, fp, fn, tn = (int(value) for value in point)
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    rng = np.random.default_rng(DETECTOR_BOOTSTRAP_SEED)
    sampled_subjects = rng.integers(
        0, len(SUBJECTS), size=(BOOTSTRAP_REPS, len(SUBJECTS))
    )
    replicate_counts = per_subject[sampled_subjects].sum(axis=1)
    bootstrap_sensitivity = _safe_ratio(
        replicate_counts[:, 0], replicate_counts[:, 0] + replicate_counts[:, 2]
    )
    bootstrap_specificity = _safe_ratio(
        replicate_counts[:, 3], replicate_counts[:, 3] + replicate_counts[:, 1]
    )
    sensitivity_ci = np.percentile(bootstrap_sensitivity, (2.5, 97.5))
    specificity_ci = np.percentile(bootstrap_specificity, (2.5, 97.5))
    stratified: list[dict[str, Any]] = []
    for arm, operator in ARM_TO_OPERATOR.items():
        arm_counts = {bucket: 0 for bucket in bucket_order}
        for subject in SUBJECTS:
            for backbone in BACKBONES:
                for protocol in MAIN_PROTOCOLS:
                    bucket = _detector_bucket(
                        indexed[(backbone, protocol, operator, subject)]
                    )
                    arm_counts[bucket] += 1
        arm_tp, arm_fp, arm_fn, arm_tn = (
            arm_counts[bucket] for bucket in bucket_order
        )
        sensitivity_denominator = arm_tp + arm_fn
        specificity_denominator = arm_tn + arm_fp
        stratified.append(
            {
                "alignment_arm": arm,
                "operator": operator,
                "n_internal_grid_cells": sum(arm_counts.values()),
                "point_estimate": {
                    **arm_counts,
                    "sensitivity": (
                        arm_tp / sensitivity_denominator
                        if sensitivity_denominator
                        else None
                    ),
                    "specificity": (
                        arm_tn / specificity_denominator
                        if specificity_denominator
                        else None
                    ),
                },
            }
        )
    return {
        "detector": "reference_mismatch_symbolic",
        "outcome": "observed_degenerate",
        "claim_scope": "descriptive_internal_grid_only",
        "independent_resampling_unit": "subject",
        "cells_are_not_treated_as_independent": True,
        "bootstrap_method": "subject-cluster percentile bootstrap",
        "bootstrap_seed": DETECTOR_BOOTSTRAP_SEED,
        "bootstrap_reps": BOOTSTRAP_REPS,
        "n_subject_clusters": len(SUBJECTS),
        "n_internal_grid_cells": int(point.sum()),
        "point_estimate": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "sensitivity": float(sensitivity),
            "specificity": float(specificity),
        },
        "sensitivity_ci95": [float(sensitivity_ci[0]), float(sensitivity_ci[1])],
        "specificity_ci95": [float(specificity_ci[0]), float(specificity_ci[1])],
        "stratified_by_arm": stratified,
        "no_alignment_tp_share": 228 / tp,
        "aggregate_is_structurally_arm_weighted": True,
        "limitation": (
            "The detector and degeneracy labels are evaluated on the same internal factorial grid; "
            "the interval quantifies subject-cluster sampling variation, not external validity. "
            "The aggregate is structurally arm-weighted: the no-alignment arm supplies 228 of "
            "321 true positives and has no detector-negative cells, so its specificity is "
            "undefined."
        ),
    }


def _find_test(
    tests: list[dict[str, Any]], *, backbone: str, comparison: str
) -> dict[str, Any]:
    matches = [
        row
        for row in tests
        if row["backbone"] == backbone and row["comparison"] == comparison
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one paired test for {backbone}/{comparison}")
    return matches[0]


def _headline_evidence(
    tests: list[dict[str, Any]], descriptive: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    descriptive_index = {
        (str(row["backbone"]), str(row["protocol"])): row for row in descriptive
    }
    claims: list[dict[str, Any]] = []
    for protocol, comparison in (
        ("P1_strict_past_ea", "per-subject vs pooled (P1)"),
        ("D1_current_sample_ea", "per-subject vs pooled (D1)"),
    ):
        test = _find_test(tests, backbone="mdm_lwf_riemann", comparison=comparison)
        medians = descriptive_index[("mdm_lwf_riemann", protocol)]
        claims.append(
            {
                "backbone": "mdm_lwf_riemann",
                "protocol": protocol,
                "comparison": comparison,
                "ea_per_subject_median_balanced_accuracy": medians["ea_per_subject"][
                    "median_balanced_accuracy"
                ],
                "ea_pooled_median_balanced_accuracy": medians["ea_pooled"][
                    "median_balanced_accuracy"
                ],
                "ea_per_subject_n_degenerate": medians["ea_per_subject"]["n_degenerate"],
                "ea_pooled_n_degenerate": medians["ea_pooled"]["n_degenerate"],
                "median_paired_delta": test["median_delta"],
                "exact_p_value": test["p_value"],
                "holm_adjusted_p": test["holm_adjusted_p"],
                "rank_biserial": test["rank_biserial"],
                "scope": "local_cached_complete_38_subjects_only",
            }
        )
    return claims


def _verify_archived_script_hashes() -> None:
    for path, expected in (
        (ARCHIVED_STATS_SCRIPT, ARCHIVED_STATS_SCRIPT_SHA256),
        (ARCHIVED_REPLICATION_SCRIPT, ARCHIVED_REPLICATION_SCRIPT_SHA256),
        (PYPROJECT, PYPROJECT_SHA256),
        (UV_LOCK, UV_LOCK_SHA256),
    ):
        payload = _read_regular_file(path)
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for archived script {path}")


def build_reanalysis() -> dict[str, Any]:
    """Build the deterministic statistical-repair record from pinned artifacts."""
    source = load_pinned_json(SOURCE_RESULT, expected_sha256=SOURCE_RESULT_SHA256)
    manifest = load_pinned_json(DATASET_MANIFEST, expected_sha256=DATASET_MANIFEST_SHA256)
    _verify_archived_script_hashes()
    pair_contract_sha256 = _verify_archived_pair_contract()
    manifest_evidence = _validate_manifest(manifest)
    indexed = _index_complete_grid(
        source, subject_class_counts=manifest_evidence.subject_class_counts
    )
    _validate_archived_detector_contingency(source, indexed)
    tests = _paired_tests(source, indexed)
    _validate_paired_test_family(tests, indexed)
    descriptive = _descriptive_summary(indexed)
    significant_count = sum(bool(row["holm_significant_at_0.05"]) for row in tests)
    return {
        "status": "STATISTICAL_REPAIR_PASS",
        "direction_status": "KILLED_WITH_EVIDENCE",
        "date": "2026-08-02",
        "repair_scope": "statistics_only_no_model_rerun",
        "source_artifacts": {
            "archived_result": {
                "path": str(SOURCE_RESULT.relative_to(BASE)),
                "sha256": SOURCE_RESULT_SHA256,
            },
            "cached_dataset_manifest": {
                "path": str(DATASET_MANIFEST.relative_to(BASE)),
                "sha256": DATASET_MANIFEST_SHA256,
            },
            "archived_statistics_script": {
                "path": str(ARCHIVED_STATS_SCRIPT.relative_to(BASE)),
                "sha256": ARCHIVED_STATS_SCRIPT_SHA256,
                "extracted_pair_contract_sha256": pair_contract_sha256,
            },
            "archived_replication_script": {
                "path": str(ARCHIVED_REPLICATION_SCRIPT.relative_to(BASE)),
                "sha256": ARCHIVED_REPLICATION_SCRIPT_SHA256,
            },
            "repair_script_sha256": hashlib.sha256(_read_regular_file(Path(__file__))).hexdigest(),
        },
        "cohort_scope": {
            "label": "pinned manifest's complete local EEGMMIDB cache on 2026-07-27",
            "n_local_complete_subjects": len(SUBJECTS),
            "n_trials_per_subject": 45,
            "n_edf_source_files": manifest_evidence.n_source_files,
            "physical_source_subjects": list(
                manifest_evidence.physical_source_subjects
            ),
            "n_factorial_grid_rows": len(indexed),
            "official_full_cohort_claimed": False,
            "external_replication_claimed": False,
            "required_wording": "pinned-manifest local cached 38-subject cohort",
            "forbidden_wording": "full official EEGMMIDB cohort",
        },
        "lineage_boundary": {
            "archived_result_embeds_manifest_sha256": False,
            "result_and_manifest_are_separately_sha256_pinned": True,
            "feature_and_label_snapshot_digest_embedded_in_result": False,
            "historical_result_to_manifest_cryptographic_binding_claimed": False,
            "limitation": (
                "The archived result predates an embedded manifest/feature/label digest. The "
                "two surviving JSON snapshots are separately pinned and internally consistent, "
                "but they cannot retrospectively prove a cryptographic result-to-input binding."
            ),
        },
        "statistical_method": {
            "paired_test": "exact conditional sign-permutation signed-rank via dynamic programming",
            "score_reconstruction": (
                "integer correct-trial counts reconstructed from pinned per-subject class counts "
                "and recalls; balanced accuracies and paired differences retained as Fractions "
                "through exact tie grouping"
            ),
            "zero_handling": "drop exact zero differences (Wilcox convention)",
            "absolute_ties": "average ranks",
            "multiple_testing": "Holm step-down across the unchanged family of 14 tests",
            "effect_size": "paired rank-biserial correlation with average absolute-tie ranks",
            "signed_rank_null_assumption": (
                "Under the paired null, signs of nonzero within-subject differences are "
                "exchangeable; equivalently, the paired-difference distribution is symmetric "
                "about zero."
            ),
            "median_interval": "subject bootstrap percentile CI",
            "median_bootstrap_seed": MEDIAN_BOOTSTRAP_SEED,
            "median_bootstrap_reps": BOOTSTRAP_REPS,
            "method_validation": (
                "unit-tested against scipy.stats.wilcoxon with exhaustive PermutationMethod "
                "on tied and zero-containing vectors"
            ),
        },
        "archived_issue": {
            "wilcoxon": (
                "The archived implementation requested method='auto' but described the result "
                "as exact; ties/zeros cause an asymptotic calculation for 13 of 14 comparisons."
            ),
            "effect_size": (
                "The archived double-argsort rank-biserial implementation did not assign average "
                "ranks to absolute ties."
            ),
            "floating_ties": (
                "Subtracting stored binary floating balanced accuracies split mathematically "
                "equal absolute differences; the repair reconstructs exact rational scores."
            ),
            "archived_evidence_preserved": True,
        },
        "paired_tests_holm_corrected": tests,
        "n_holm_significant_at_0.05": significant_count,
        "descriptive_medians_and_ranking": descriptive,
        "internal_failure_analysis_evidence": _headline_evidence(tests, descriptive),
        "reference_mismatch_detector": _detector_summary(indexed),
        "reproducibility_environment": {
            "python_constraint": ">=3.12,<3.13",
            "python_version": ".".join(str(part) for part in sys.version_info[:3]),
            "numpy_version": importlib.metadata.version("numpy"),
            "scipy_version": importlib.metadata.version("scipy"),
            "pyproject_sha256": PYPROJECT_SHA256,
            "uv_lock_sha256": UV_LOCK_SHA256,
            "cross_environment_bit_identity_claimed": False,
        },
        "discreteness_note": {
            "n_subjects": len(SUBJECTS),
            "theoretical_min_two_sided_p_without_zeros": 2.0 / (2.0 ** len(SUBJECTS)),
            "is_power_analysis": False,
            "supports_equivalence_claim": False,
            "interpretation": (
                "Attainable-p discreteness is an algebraic property of the test. It neither "
                "estimates power nor licenses equivalence or absence-of-effect claims."
            ),
        },
        "claim_boundary": {
            "direction_submission_claim_allowed": False,
            "backbone_invariant_claim_allowed": False,
            "industry_common_bug_claim_allowed": False,
            "strict_protocol_superiority_claim_allowed": False,
            "detector_external_generalization_allowed": False,
            "causal_claim_allowed": False,
            "allowed": (
                "The exact N=38 comparisons and detector summaries may be retained only as a "
                "descriptive internal engineering/failure-analysis artifact. They do not satisfy "
                "the direction-level publication gate."
            ),
            "required_disclosure": (
                "The earlier N=9 result was viewed before expanding to the locally available 38; "
                "the repair changes statistical computation only and is not a new replication. "
                "The required external-implementation gate found 0/2 matching defects, so the "
                "portfolio status is KILLED_WITH_EVIDENCE."
            ),
        },
    }


def _canonical_json(payload: dict[str, Any]) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _write_exclusive_or_verify(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o644)
        view = memoryview(payload)
        written = 0
        while written < len(payload):
            written += os.write(descriptor, view[written:])
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = -1
        try:
            os.link(temporary_path, path, follow_symlinks=False)
        except FileExistsError as error:
            if _read_regular_file(path) != payload:
                raise FileExistsError(
                    f"refusing to overwrite non-identical versioned artifact: {path}"
                ) from error
            return
        directory_descriptor = os.open(
            path.parent, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary_path.unlink(missing_ok=True)


def main() -> int:
    """Write the versioned repair JSON and exact SHA-256 sidecar without overwriting."""
    payload = _canonical_json(build_reanalysis())
    _write_exclusive_or_verify(OUTPUT, payload)
    digest = hashlib.sha256(payload).hexdigest()
    sidecar = OUTPUT.with_suffix(".json.sha256")
    sidecar_payload = f"{digest}  {OUTPUT.name}\n".encode()
    _write_exclusive_or_verify(sidecar, sidecar_payload)
    print(f"STATISTICAL_REPAIR_PASS: {OUTPUT}")
    print(f"SHA256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
