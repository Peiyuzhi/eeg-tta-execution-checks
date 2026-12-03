"""第二个 backbone：Riemannian tangent space + 逻辑回归。

## 为什么是这个

失配失效如果只在 MDM 上出现，那就是 MDM 的性质而不是协议的性质。第二个 backbone
的唯一作用是回答「换个分类器还成立吗」。选它是因为：纯 CPU、零新依赖
（pyriemann 0.12 + scikit-learn 1.9.0 已在锁定环境里）、确定性（`lbfgs` 固定
`max_iter`，无随机初始化），因此和 backbone 1 一样不引入 seed 方差。

**不复用 `model.py`**：那里的 `SourceModelBundle` 与已存档 checkpoint 的
`state_sha256` 指纹绑定，动它就毁掉 2026-07-23 的可核对性。本模块是并列的新路径。

预测侧刻意**照抄** `cli.py:123-128` 的参考选择逻辑（见 `predict_adapter`），
这样失配才是同一个失配，而不是新写的另一个 bug。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression

from mi_tta_audit.alignment import (
    FrozenEuclideanAlignment,
    RunningEuclideanAlignment,
    inverse_sqrt_spd,
    subject_reference,
)
from mi_tta_audit.hashing import array_digest, canonical_json_bytes, sha256_bytes
from mi_tta_audit.io import load_feature_stream, load_label_vault
from mi_tta_audit.model import DEFAULT_SUBJECT_POOL, _source_reference
from mi_tta_audit.stream import ProtocolTiming

#: 冻结的分类器超参数。lbfgs 无随机性 ⇒ 与 backbone 1 一样对 seed 不敏感。
LOGREG_C = 1.0
LOGREG_MAX_ITER = 500
EPSILON = 1e-7


@dataclass
class TangentSpaceBundle:
    """Tangent-space source checkpoint（与 `SourceModelBundle` 并列，不互相替代）。"""

    tangent_space: TangentSpace
    classifier: LogisticRegression
    source_reference: NDArray[np.float64]
    source_subjects: tuple[int, ...]
    outer_target: int
    seed: int
    n_training_trials: int
    alignment: str
    epsilon: float = EPSILON


class FrozenTangentSpacePredictor:
    """只读单 trial 预测器，接口与 `stream.Predictor` 协议一致。"""

    def __init__(self, bundle: TangentSpaceBundle) -> None:
        self.bundle = bundle

    @property
    def state_digest(self) -> str:
        """把所有影响未来预测的拟合量摘要化，隐藏改动即可被 stream runner 抓到。"""
        payload = {
            "model": f"source_tangentspace_logreg_{self.bundle.alignment}:v1",
            "reference": array_digest(np.asarray(self.bundle.tangent_space.reference_)),
            "coef": array_digest(np.asarray(self.bundle.classifier.coef_)),
            "intercept": array_digest(np.asarray(self.bundle.classifier.intercept_)),
            "classes": array_digest(np.asarray(self.bundle.classifier.classes_)),
            "source_reference": array_digest(self.bundle.source_reference),
            "source_subjects": list(self.bundle.source_subjects),
            "outer_target": self.bundle.outer_target,
            "n_training_trials": self.bundle.n_training_trials,
            "epsilon": self.bundle.epsilon,
        }
        return sha256_bytes(canonical_json_bytes(payload))

    def predict_proba(self, x: NDArray[np.floating]) -> NDArray[np.float64]:
        """LWF 协方差 → 切空间投影 → 逻辑回归后验。"""
        trial = np.asarray(x, dtype=np.float64)
        covariance = Covariances(estimator="lwf").transform(trial[np.newaxis, ...])
        features = self.bundle.tangent_space.transform(covariance)
        return np.asarray(self.bundle.classifier.predict_proba(features)[0], dtype=np.float64)


def train_tangent_space_model(
    feature_dir: Path,
    label_dir: Path,
    target_subject: int,
    seed: int,
    alignment: str,
    subject_pool: tuple[int, ...] = DEFAULT_SUBJECT_POOL,
) -> TangentSpaceBundle:
    """按指定对齐臂训练一个 target-excluded 的切空间 checkpoint。

    训练侧白化与 `model.train_source_model` 完全同构（同一个 `inverse_sqrt_spd`、
    同一个 `subject_reference`），因此两个 backbone 的差只来自分类器。

    `subject_pool` 默认 BNCI 的 1..9，保持既有行为逐位不变；2026-07-27 加这个参数
    是为了解除「硬编码 9 被试」这个实现限制（它是统计功效的直接瓶颈）。
    """
    if alignment not in ("global", "per-subject", "none"):
        raise ValueError("alignment must be 'global', 'per-subject' or 'none'")
    source_subjects = tuple(s for s in subject_pool if s != target_subject)
    reference, reference_count = _source_reference(feature_dir, label_dir, source_subjects)
    pooled_whitener = inverse_sqrt_spd(reference, epsilon=EPSILON)

    covariance_batches: list[NDArray[np.float64]] = []
    label_batches: list[NDArray[np.int64]] = []
    for subject in source_subjects:
        stream = load_feature_stream(feature_dir / f"sub-{subject:02d}.npz")
        vault = load_label_vault(label_dir / f"sub-{subject:02d}.npz")
        mask = np.asarray(vault.score_eligible, dtype=bool)
        trials = np.asarray(stream.x[mask], dtype=np.float64)
        if alignment == "global":
            aligned = np.einsum("ij,tjk->tik", pooled_whitener, trials)
        elif alignment == "per-subject":
            own, _ = subject_reference(feature_dir, label_dir, subject)
            aligned = np.einsum("ij,tjk->tik", inverse_sqrt_spd(own, epsilon=EPSILON), trials)
        else:
            aligned = trials
        covariance_batches.append(Covariances(estimator="lwf").transform(aligned))
        label_batches.append(np.asarray(vault.labels, dtype=np.int64)[mask])

    covariances = np.concatenate(covariance_batches)
    labels = np.concatenate(label_batches)
    if len(covariances) != reference_count:
        raise RuntimeError("source reference and classifier training counts differ")

    tangent_space = TangentSpace(metric="riemann").fit(covariances)
    features = tangent_space.transform(covariances)
    classifier = LogisticRegression(
        C=LOGREG_C, max_iter=LOGREG_MAX_ITER, solver="lbfgs", random_state=seed
    ).fit(features, labels)
    return TangentSpaceBundle(
        tangent_space=tangent_space,
        classifier=classifier,
        source_reference=reference,
        source_subjects=source_subjects,
        outer_target=target_subject,
        seed=seed,
        n_training_trials=len(labels),
        alignment=alignment,
    )


def predict_adapter(
    protocol: ProtocolTiming, source_reference: NDArray[np.float64], epsilon: float = EPSILON
) -> FrozenEuclideanAlignment | RunningEuclideanAlignment:
    """复刻 `cli.py:123-128` 的预测侧参考选择 —— 一个字都不改。

    照抄是刻意的：backbone 2 必须踩**同一个**失配，否则两个 backbone 的对比说明不了
    「失配是协议层缺陷、与分类器无关」。
    """
    if protocol is ProtocolTiming.SOURCE_ONLY:
        return FrozenEuclideanAlignment(source_reference, epsilon=epsilon)
    return RunningEuclideanAlignment(epsilon=epsilon, fallback_reference=source_reference)
