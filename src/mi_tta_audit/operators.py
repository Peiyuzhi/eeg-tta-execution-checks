"""三个对齐算子的精确定义，以及训练侧 / 预测侧参考语义的匹配矩阵。

## 为什么需要这个模块

`model.py` 已经实现了三条**训练侧**臂（`global` / `per-subject` / `none`），
`cli.py` 也已经有**预测侧**的参考选择。但两侧从来没有被放在一起写下来过 ——
于是「训练按 A 白化、预测按 B 白化」这种组合可以静默存在：不抛异常、不改 shape、
accuracy 照样有值。本模块把两侧语义显式化，使「是否匹配」变成可计算、可测试、
可落盘的判断，而不是读代码时的直觉。

## 三个算子（术语固定，全项目统一）

- `ea_per_subject` —— 标准 EA（He & Wu 2019 语义）：**每个被试用自己的**平均协方差做参考。
- `ea_pooled` —— 错误的混池 EA：所有 source 被试**共用一个**平均协方差做参考。
- `no_alignment` —— 不做任何白化（恒等算子），作为下界对照。

## source-only comparator 的语义匹配

「语义匹配的 source-only comparator」不是第四个算子，而是一个**映射**：
给定训练侧算子与目标信息预算，返回预测侧**唯一语义自洽**的参考类型。
关键结论（是定义的推论，不是实验发现）：

> `ea_per_subject` 在「零目标信息」预算下**没有**语义匹配的 source-only comparator ——
> 逐被试参考按定义要从被试自身数据估计，而 source-only 不许碰目标数据。

因此拿 pooled 参考去给 per-subject 臂做 source-only 基线，测到的是失配伪影，
不是「没有适配的性能」。

## 与检测器的关系

`detectors.detect_reference_mismatch` 消费的是**摘要**。本模块提供两级证据：

1. 符号级（总是有定义）：`predict_reference_kind` vs `matched_predict_reference`。
2. 摘要级（两侧都是具体矩阵时）：`array_digest` 逐位比较，是硬证据。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mi_tta_audit.alignment import inverse_sqrt_spd, trial_covariance
from mi_tta_audit.hashing import array_digest

FloatArray = NDArray[np.float64]

#: 预测侧参考的类型标签。`undefined_under_source_only` 是一个**真值**，不是缺失值。
REFERENCE_POOLED_SOURCE = "pooled_source"
REFERENCE_OWN_SUBJECT = "own_subject"
REFERENCE_IDENTITY = "identity"
REFERENCE_TARGET_RUNNING = "target_running"
REFERENCE_UNDEFINED = "undefined_under_source_only"

#: 目标信息预算。`none` = source-only；其余三档都允许读无标签目标 trial。
TARGET_INFO_NONE = "none"
TARGET_INFO_PAST_ONLY = "past_only"
TARGET_INFO_CURRENT_SAMPLE = "current_sample"
TARGET_INFO_FULL = "full"

#: CLI 协议 → 目标信息预算。P0 走 `cli.py:124`，P1/D1 走 `cli.py:126-128`。
PROTOCOL_TARGET_INFO: dict[str, str] = {
    "P0_source": TARGET_INFO_NONE,
    "P1_strict_past_ea": TARGET_INFO_PAST_ONLY,
    "D1_current_sample_ea": TARGET_INFO_CURRENT_SAMPLE,
}


@dataclass(frozen=True)
class AlignmentOperator:
    """一个训练侧对齐算子的冻结定义。"""

    name: str
    train_reference_kind: str
    model_arm: str
    description: str


OPERATORS: dict[str, AlignmentOperator] = {
    "ea_per_subject": AlignmentOperator(
        name="ea_per_subject",
        train_reference_kind=REFERENCE_OWN_SUBJECT,
        model_arm="per-subject",
        description="标准 EA：每个 source 被试用自身平均协方差做白化参考。",
    ),
    "ea_pooled": AlignmentOperator(
        name="ea_pooled",
        train_reference_kind=REFERENCE_POOLED_SOURCE,
        model_arm="global",
        description="错误 pooled EA：所有 source 被试共用一个平均协方差做白化参考。",
    ),
    "no_alignment": AlignmentOperator(
        name="no_alignment",
        train_reference_kind=REFERENCE_IDENTITY,
        model_arm="none",
        description="不做白化的恒等算子，作为下界对照。",
    ),
}

#: `model.ALIGNMENTS` 的臂名 → 算子名，方便从已存档 checkpoint 反查。
ARM_TO_OPERATOR: dict[str, str] = {op.model_arm: name for name, op in OPERATORS.items()}


# --- 算子本体 -------------------------------------------------------------


def mean_covariance(trials: NDArray[np.floating]) -> FloatArray:
    """一批 trial 的平均去均值协方差，与 `model._source_reference` 用同一个估计量。"""
    stack = np.asarray(trials, dtype=np.float64)
    if stack.ndim != 3:
        raise ValueError("trials must have shape (n_trials, n_channels, n_samples)")
    if stack.shape[0] == 0:
        raise ValueError("trials 为空")
    total: FloatArray | None = None
    for trial in stack:
        covariance = trial_covariance(trial)
        total = covariance.copy() if total is None else total + covariance
    assert total is not None
    return total / stack.shape[0]


def pooled_reference(trials_by_subject: Mapping[int, NDArray[np.floating]]) -> FloatArray:
    """混池参考：把所有被试的 trial 当成一个池子求平均协方差。

    与逐被试参考的**加权平均**在 trial 数不等时并不相同，这里按 trial 计数加权，
    与 `model._source_reference` 的累加/计数写法逐位等价。
    """
    if not trials_by_subject:
        raise ValueError("trials_by_subject 为空")
    total: FloatArray | None = None
    count = 0
    for subject in sorted(trials_by_subject):
        stack = np.asarray(trials_by_subject[subject], dtype=np.float64)
        for trial in stack:
            covariance = trial_covariance(trial)
            total = covariance.copy() if total is None else total + covariance
            count += 1
    if total is None or count == 0:
        raise ValueError("没有可用 trial")
    return total / count


def apply_operator(
    operator: str,
    trials_by_subject: Mapping[int, NDArray[np.floating]],
    epsilon: float = 1e-7,
) -> dict[int, FloatArray]:
    """按指定算子白化每个被试的 trial，返回 `{subject: aligned}`。

    三个算子只差在「参考怎么聚合」，协方差估计量与白化函数完全共用，
    因此两条臂的差不可能来自估计量差异。
    """
    if operator not in OPERATORS:
        raise ValueError(f"unknown operator {operator!r}; expected one of {sorted(OPERATORS)}")
    if not trials_by_subject:
        raise ValueError("trials_by_subject 为空")

    if operator == "ea_pooled":
        whitener = inverse_sqrt_spd(pooled_reference(trials_by_subject), epsilon)
        return {
            subject: np.einsum(
                "ij,tjk->tik", whitener, np.asarray(trials_by_subject[subject], dtype=np.float64)
            )
            for subject in sorted(trials_by_subject)
        }
    if operator == "no_alignment":
        return {
            subject: np.asarray(trials_by_subject[subject], dtype=np.float64).copy()
            for subject in sorted(trials_by_subject)
        }
    aligned: dict[int, FloatArray] = {}
    for subject in sorted(trials_by_subject):
        stack = np.asarray(trials_by_subject[subject], dtype=np.float64)
        own = inverse_sqrt_spd(mean_covariance(stack), epsilon)
        aligned[subject] = np.einsum("ij,tjk->tik", own, stack)
    return aligned


# --- 语义匹配矩阵 ---------------------------------------------------------


def matched_predict_reference(operator: str, target_information: str) -> str:
    """训练侧算子 + 目标信息预算 ⇒ 预测侧**唯一**语义自洽的参考类型。"""
    if operator not in OPERATORS:
        raise ValueError(f"unknown operator {operator!r}")
    if target_information not in (
        TARGET_INFO_NONE,
        TARGET_INFO_PAST_ONLY,
        TARGET_INFO_CURRENT_SAMPLE,
        TARGET_INFO_FULL,
    ):
        raise ValueError(f"unknown target_information {target_information!r}")

    if operator == "ea_pooled":
        # 混池参考在训练期就冻结了，部署时可用；碰目标数据反而偏离训练空间。
        return REFERENCE_POOLED_SOURCE
    if operator == "no_alignment":
        return REFERENCE_IDENTITY
    # ea_per_subject：逐被试参考按定义要从被试自身数据估计。
    if target_information == TARGET_INFO_NONE:
        return REFERENCE_UNDEFINED
    return REFERENCE_TARGET_RUNNING


def cli_predict_reference(protocol: str) -> str:
    """`cli.py` 实际使用的预测侧参考类型 —— 与训练臂**无关**，这正是缺陷所在。

    - `cli.py:124`  `FrozenEuclideanAlignment(bundle.source_reference, …)`
    - `cli.py:126`  `RunningEuclideanAlignment(…, fallback_reference=bundle.source_reference)`

    `bundle.source_reference` 由 `model.train_source_model` 在**任何**臂下都按混池算出
    （`model.py:153`），所以 P0 永远走 pooled，P1/D1 只有第一条 trial 走 pooled 回退。
    """
    if protocol not in PROTOCOL_TARGET_INFO:
        raise ValueError(f"unknown protocol {protocol!r}")
    if protocol == "P0_source":
        return REFERENCE_POOLED_SOURCE
    return REFERENCE_TARGET_RUNNING


def mismatch_matrix() -> list[dict[str, Any]]:
    """枚举 3 算子 × 3 协议，标出 `cli.py` 的实际参考与语义匹配参考是否一致。"""
    rows: list[dict[str, Any]] = []
    for operator in ("ea_pooled", "ea_per_subject", "no_alignment"):
        for protocol in ("P0_source", "P1_strict_past_ea", "D1_current_sample_ea"):
            target_information = PROTOCOL_TARGET_INFO[protocol]
            matched = matched_predict_reference(operator, target_information)
            actual = cli_predict_reference(protocol)
            rows.append(
                {
                    "operator": operator,
                    "model_arm": OPERATORS[operator].model_arm,
                    "protocol": protocol,
                    "target_information": target_information,
                    "matched_predict_reference": matched,
                    "cli_actual_predict_reference": actual,
                    "is_mismatch": bool(actual != matched),
                }
            )
    return rows


def operator_digests(aligned: Mapping[int, NDArray[np.floating]]) -> dict[str, str]:
    """把一次算子输出压成逐被试摘要，用于契约测试与落盘。"""
    return {str(subject): array_digest(np.asarray(aligned[subject])) for subject in sorted(aligned)}


def frozen_definitions() -> dict[str, Any]:
    """把算子定义与匹配矩阵落盘，事后可核对没被改过。"""
    return {
        "operators": {
            name: {
                "train_reference_kind": op.train_reference_kind,
                "model_arm": op.model_arm,
                "description": op.description,
            }
            for name, op in OPERATORS.items()
        },
        "protocol_target_information": dict(PROTOCOL_TARGET_INFO),
        "mismatch_matrix": mismatch_matrix(),
    }


def subject_reference_identity_error(
    aligned: Mapping[int, NDArray[np.floating]],
) -> dict[str, float]:
    """白化后每个被试自身参考与单位阵的最大偏差 —— 契约测试用的量化判据。"""
    errors: dict[str, float] = {}
    for subject in sorted(aligned):
        reference = mean_covariance(np.asarray(aligned[subject]))
        identity = np.eye(reference.shape[0])
        errors[str(subject)] = float(np.abs(reference - identity).max())
    return errors


def negative_adaptation(
    method_scores: Sequence[float], comparator_scores: Sequence[float]
) -> dict[str, Any]:
    """`negative_adaptation = score(method) - score(comparator)`，逐被试配对。

    comparator **必须**是语义匹配的 source-only 结果；用失配的 comparator 算出来的
    负迁移率是伪影。本函数不检查这一点，调用方负责传对 —— 但结果 JSON 里必须记下
    comparator 的 `operator` 与 `is_mismatch`。
    """
    method = np.asarray(method_scores, dtype=np.float64)
    comparator = np.asarray(comparator_scores, dtype=np.float64)
    if method.shape != comparator.shape:
        raise ValueError("配对长度必须相同")
    if method.size == 0:
        raise ValueError("空序列")
    deltas = method - comparator
    return {
        "n": int(method.size),
        "deltas": [float(value) for value in deltas],
        "n_negative": int(np.count_nonzero(deltas < 0.0)),
        "negative_rate": float(np.count_nonzero(deltas < 0.0) / deltas.size),
        "mean_delta": float(deltas.mean()),
        "median_delta": float(np.median(deltas)),
        "worst_delta": float(deltas.min()),
    }
