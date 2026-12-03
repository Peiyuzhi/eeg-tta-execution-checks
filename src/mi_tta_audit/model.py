"""Minimal source-only LWF covariance + Riemannian MDM checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from numpy.typing import NDArray
from pyriemann.classification import MDM
from pyriemann.estimation import Covariances

from mi_tta_audit.alignment import (
    inverse_sqrt_spd,
    subject_reference,
    trial_covariance,
)
from mi_tta_audit.hashing import array_digest, canonical_json_bytes, sha256_bytes, sha256_file
from mi_tta_audit.io import load_feature_stream, load_label_vault, write_json


@dataclass
class SourceModelBundle:
    """Serialized source checkpoint and provenance."""

    classifier: MDM
    source_reference: NDArray[np.float64]
    source_subjects: tuple[int, ...]
    outer_target: int
    seed: int
    n_training_trials: int
    covariance_estimator: str = "lwf"
    classifier_metric: str = "riemann"
    epsilon: float = 1e-7
    # 2026-07-26（T22）新增。默认 "global" ⇒ 旧 pickle 反序列化后走 dataclass 类属性，
    # 取到的仍是 "global"，已存档 checkpoint 的 state 摘要因此逐位不变。
    alignment: str = "global"
    # 空模型标记。旧 pickle 反序列化后取到类属性 False，判读正确。
    shuffle_source_labels: bool = False


ALIGNMENTS = ("global", "per-subject", "none")

# 每条臂一个模型标签。"global" 这一行的字符串**不许改** —— 它进 state 摘要，
# 改了就毁掉已存档 checkpoint 的 c0dcd04b… 指纹。
_MODEL_TAG = {
    "global": "source_lwf_mdm_global_source_ea",
    "per-subject": "source_lwf_mdm_per_subject_ea",
    "none": "source_lwf_mdm_no_ea",
}


def model_state_digest(bundle: SourceModelBundle) -> str:
    """Hash all fitted arrays and frozen choices that affect future predictions."""
    covmeans = np.asarray(bundle.classifier.covmeans_, dtype=np.float64)
    classes = np.asarray(bundle.classifier.classes_)
    payload = {
        "model": f"{_MODEL_TAG[bundle.alignment]}:v1",
        "source_reference": array_digest(bundle.source_reference),
        "covmeans": array_digest(covmeans),
        "classes": array_digest(classes),
        "source_subjects": list(bundle.source_subjects),
        "outer_target": bundle.outer_target,
        "seed": bundle.seed,
        "n_training_trials": bundle.n_training_trials,
        "covariance_estimator": bundle.covariance_estimator,
        "classifier_metric": bundle.classifier_metric,
        "epsilon": bundle.epsilon,
    }
    if bundle.shuffle_source_labels:
        # 只在空模型臂上追加这个键 —— 真实臂的 payload 保持与 2026-07-23 逐字节相同
        payload["shuffle_source_labels"] = True
    return sha256_bytes(canonical_json_bytes(payload))


class FrozenMDMPredictor:
    """Read-only single-trial predictor backed by a frozen MDM bundle."""

    def __init__(self, bundle: SourceModelBundle) -> None:
        self.bundle = bundle

    @property
    def state_digest(self) -> str:
        """Recompute fitted-state digest so hidden mutation is detectable."""
        return model_state_digest(self.bundle)

    def predict_proba(self, x: NDArray[np.floating]) -> NDArray[np.float64]:
        """Estimate LWF covariance and return MDM class probabilities."""
        trial = np.asarray(x, dtype=np.float64)
        covariance = Covariances(estimator=self.bundle.covariance_estimator).transform(
            trial[np.newaxis, ...]
        )
        return np.asarray(self.bundle.classifier.predict_proba(covariance)[0], dtype=np.float64)


def _source_reference(
    feature_dir: Path, label_dir: Path, source_subjects: tuple[int, ...]
) -> tuple[NDArray[np.float64], int]:
    covariance_sum: NDArray[np.float64] | None = None
    count = 0
    for subject in source_subjects:
        stream = load_feature_stream(feature_dir / f"sub-{subject:02d}.npz")
        labels = load_label_vault(label_dir / f"sub-{subject:02d}.npz")
        for x, score_eligible in zip(stream.x, labels.score_eligible or (), strict=True):
            if not score_eligible:
                continue
            covariance = trial_covariance(x)
            covariance_sum = (
                covariance.copy() if covariance_sum is None else covariance_sum + covariance
            )
            count += 1
    if covariance_sum is None or count == 0:
        raise ValueError("no artifact-free source trials")
    return covariance_sum / count, count


#: BNCI2014-001 的被试池。**默认值不许改** —— 它决定 `source_subjects=None` 时的默认取值，
#: 进而决定已存档 checkpoint 的 state 摘要。别的数据集通过 `subject_pool` 参数传入。
DEFAULT_SUBJECT_POOL: tuple[int, ...] = tuple(range(1, 10))


def train_source_model(
    feature_dir: Path,
    label_dir: Path,
    target_subject: int,
    seed: int,
    output: Path,
    source_subjects: tuple[int, ...] | None = None,
    alignment: str = "global",
    shuffle_source_labels: bool = False,
    subject_pool: tuple[int, ...] = DEFAULT_SUBJECT_POOL,
) -> dict[str, object]:
    """Train one target-excluded checkpoint and save a provenance sidecar.

    Args:
        source_subjects: explicit source set. Defaults to all subjects except
            ``target_subject`` — this preserves the archived behaviour bit-for-bit.
        alignment: ``"global"`` (single pooled reference, the archived behaviour),
            ``"per-subject"`` (standard EA) or ``"none"`` (no whitening at all).
            All arms are reported side by side, never swapped.
        shuffle_source_labels: permute the source labels with ``seed`` before
            fitting, producing a null model that establishes the chance floor.
            **Never use for a reported result** — only as an explicit null arm.
        subject_pool: the cohort this dataset has. Defaults to BNCI2014-001's
            1..9, which keeps the archived behaviour bit-for-bit. 2026-07-27:
            这个参数取代了原来写死的 ``range(1, 10)`` —— 写死是**实现限制**，
            它把 EEGMMIDB 的 38 个可用被试硬压成 9，直接决定了统计功效。
    """
    if target_subject not in subject_pool:
        raise ValueError(f"target_subject must be in {subject_pool}")
    if alignment not in ALIGNMENTS:
        raise ValueError("alignment must be 'global', 'per-subject' or 'none'")
    if source_subjects is None:
        source_subjects = tuple(subject for subject in subject_pool if subject != target_subject)
    elif target_subject in source_subjects:
        # 泄漏防火墙：outer target 绝不许进 source 训练集
        raise ValueError(f"outer target {target_subject} must not appear in source_subjects")
    else:
        source_subjects = tuple(source_subjects)
    # source_reference 无论哪条臂都照算：predict 侧的 P0 冻结参考 / P1·D1 回退参考都取它，
    # 保持 predict 路径一字不改。per-subject 臂只改**训练侧**怎么白化。
    reference, reference_count = _source_reference(feature_dir, label_dir, source_subjects)
    whitener = inverse_sqrt_spd(reference, epsilon=1e-7)

    covariance_batches: list[NDArray[np.float64]] = []
    label_batches: list[NDArray[np.int64]] = []
    for subject in source_subjects:
        stream = load_feature_stream(feature_dir / f"sub-{subject:02d}.npz")
        vault = load_label_vault(label_dir / f"sub-{subject:02d}.npz")
        mask = np.asarray(vault.score_eligible, dtype=bool)
        trials = np.asarray(stream.x[mask], dtype=np.float64)
        if alignment == "global":
            aligned = np.einsum("ij,tjk->tik", whitener, trials)
        elif alignment == "per-subject":
            own_reference, _ = subject_reference(feature_dir, label_dir, subject)
            aligned = np.einsum(
                "ij,tjk->tik", inverse_sqrt_spd(own_reference, epsilon=1e-7), trials
            )
        else:  # "none" —— 完全不做 EA 白化的裸 MDM
            aligned = trials
        covariance_batches.append(Covariances(estimator="lwf").transform(aligned))
        label_batches.append(np.asarray(vault.labels, dtype=np.int64)[mask])

    covariances = np.concatenate(covariance_batches)
    labels = np.concatenate(label_batches)
    if len(covariances) != reference_count:
        raise RuntimeError("source reference and classifier training counts differ")
    if shuffle_source_labels:
        # 空模型臂：只打乱标签，协方差一个都不动 ⇒ 剩下的准确率就是 chance 地板
        labels = np.random.default_rng(seed).permutation(labels)
    classifier = MDM(metric="riemann", n_jobs=1)
    classifier.fit(covariances, labels)
    bundle = SourceModelBundle(
        classifier=classifier,
        source_reference=reference,
        source_subjects=source_subjects,
        outer_target=target_subject,
        seed=seed,
        n_training_trials=len(labels),
        alignment=alignment,
        shuffle_source_labels=shuffle_source_labels,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output, compress=3)
    provenance = {
        "model": _MODEL_TAG[alignment],
        "alignment": alignment,
        "shuffle_source_labels": shuffle_source_labels,
        "fitted_on_subjects": list(source_subjects),
        "outer_target": target_subject,
        "outer_target_opened_during_fit": False,
        "seed": seed,
        "n_training_trials": len(labels),
        "source_artifact_trials_excluded_from_fit": True,
        "source_reference_trials": reference_count,
        "state_sha256": model_state_digest(bundle),
        "file_sha256": sha256_file(output),
    }
    write_json(output.with_suffix(output.suffix + ".json"), provenance)
    return provenance


def load_source_model(path: Path) -> SourceModelBundle:
    """Load and validate a serialized source checkpoint."""
    bundle = joblib.load(path)
    if not isinstance(bundle, SourceModelBundle):
        raise TypeError("checkpoint is not a SourceModelBundle")
    if bundle.outer_target in bundle.source_subjects:
        raise ValueError("checkpoint provenance includes the outer target")
    return bundle
