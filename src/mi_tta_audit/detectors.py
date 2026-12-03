"""MI-TTA 静默失效检测器（任务书点名的 6 类）。

## 为什么是这个模块

2026-07-27 用户拍板把头条收窄为：

> 给出一套可执行的 MI-TTA 失效检测器，并展示 pooled / reference-mismatch 变体
> 如何**静默**制造常数预测器与负迁移 —— 失效不报错、指标看起来正常。

「静默」是关键：下面每一类失效都**不会抛异常**，跑完照样出 JSON、照样有 accuracy，
只有专门去看才看得见。本模块把「专门去看」变成可复用、可落盘、判据先冻结的代码。

**不得把这些失效描述成行业现象。** 本机唯一一份公开 EA 实现
(`eeg-otta/eeg_otta/utils/alignment.py:29`) 是逐 domain 对齐；
`pyriemann.transfer.TLCenter` 同样是逐 domain。这些坑是**本项目踩的**，
检测器抓到了 —— 这才是可写的事实。

## 判据冻结（先声明，后测量）

阈值全部写死在本文件顶部常量里，且在跑第二数据集 / 四分类之前落盘。
任何事后调整都必须在 `DECISION_LOG` 里留痕并说明理由。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

# --- 冻结判据（2026-07-27 声明，测量之前）---------------------------------

#: 单一类别占比达到此值即判为常数预测器。0.99 而非 1.0：留出个别 trial 的抖动。
CONSTANT_MODAL_FRACTION = 0.99
#: 协方差条件数超过此值判为数值塌陷（float64 的有效精度约 1e16，留四个数量级余量）。
COLLAPSE_CONDITION_NUMBER = 1e12
#: `inverse_sqrt_spd` 的特征值地板被触发的比例超过此值即判为塌陷。
#: 地板一旦生效，白化就不再是「白化」，而是被 epsilon 支配。
COLLAPSE_FLOOR_HIT_RATE = 0.0
#: 判 kappa 恒零指纹时允许的数值容差。
KAPPA_ZERO_ATOL = 1e-12
#: macro-F1 与解析预期值比对时的容差。
MACRO_F1_ATOL = 1e-9

#: 事后修改留痕。冻结判据本身（上面四个阈值）一个都没动。
DECISION_LOG: tuple[dict[str, str], ...] = (
    {
        "date": "2026-07-27",
        "change": "修正 constant_prediction 的『恒定输出指纹』代数式",
        "was": "macro_f1 == 1/k",
        "now": "macro_f1 == 2*n_c / (k*(n_c + N))，n_c = 被恒定预测的那一类的真实样本数",
        "reason": (
            "原式只在 k 个类完全等频时才近似成立，且即使等频也不对："
            "常数预测器对被预测类 c 有 recall=1、precision=n_c/N ⇒ F1_c = 2*n_c/(n_c+N)，"
            "其余类 F1=0 ⇒ macro_f1 = 2*n_c/(k*(n_c+N))。k=2 等频时是 1/3 而不是 1/2。"
            "实测：整张 324-cell 网格上原式命中 0 次，而其中确有 127 个 cell 触发了主判据"
            "（modal_fraction >= 0.99）⇒ 原式是死代码。"
        ),
        "impact": (
            "零影响于已上报的任何数字：指纹只是 constant_prediction 的**次要**触发条件，"
            "主判据 CONSTANT_MODAL_FRACTION 未改，触发计数不变。"
        ),
    },
)


def expected_constant_macro_f1(
    n_true_of_predicted_class: int, n_total: int, n_classes: int
) -> float:
    """常数预测器的 macro-F1 解析值（不假设类平衡）。"""
    if n_classes <= 0 or n_total <= 0:
        raise ValueError("n_classes 与 n_total 必须为正")
    return 2.0 * n_true_of_predicted_class / (n_classes * (n_true_of_predicted_class + n_total))


@dataclass(frozen=True)
class DetectorVerdict:
    """一条检测结论。`triggered=True` 表示检出失效。"""

    name: str
    triggered: bool
    statistic: float | None
    threshold: float | None
    detail: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- 1. 常数预测 ----------------------------------------------------------


def detect_constant_prediction(
    y_pred: Sequence[int] | NDArray[np.integer],
    y_true: Sequence[int] | NDArray[np.integer] | None = None,
) -> DetectorVerdict:
    """预测塌成单一类别。

    附带识别「恒定输出指纹」：`kappa == 0` 且 `macro_f1` 恰好等于常数预测器的解析值
    `2*n_c / (k*(n_c + N))`（见 `expected_constant_macro_f1`）。这个组合是常数预测器的
    **代数恒等式**，不是巧合 —— 见工作区 `memory/可复现性不等于正确性.md`。
    指纹命中时即使占比没到 0.99 也判 triggered。

    ⚠️ 2026-07-27 修正：原实现写的是 `macro_f1 == 1/k`，那不是常数预测器的恒等式
    （k=2 等频时真值是 1/3）。详见 `DECISION_LOG`。
    """
    pred = np.asarray(y_pred)
    if pred.size == 0:
        raise ValueError("y_pred 为空")
    _, counts = np.unique(pred, return_counts=True)
    modal_fraction = float(counts.max() / pred.size)

    detail: dict[str, Any] = {
        "n": int(pred.size),
        "n_distinct_classes": int(np.unique(pred).size),
        "modal_fraction": modal_fraction,
    }

    fingerprint = False
    if y_true is not None:
        from sklearn.metrics import cohen_kappa_score, f1_score

        truth = np.asarray(y_true)
        n_classes = int(np.unique(truth).size)
        kappa = float(cohen_kappa_score(truth, pred))
        macro_f1 = float(f1_score(truth, pred, average="macro"))
        modal_class = int(np.unique(pred)[int(np.argmax(counts))])
        n_true_of_modal = int(np.count_nonzero(truth == modal_class))
        expected = expected_constant_macro_f1(n_true_of_modal, int(truth.size), n_classes)
        fingerprint = bool(
            abs(kappa) <= KAPPA_ZERO_ATOL
            and n_classes > 0
            and abs(macro_f1 - expected) <= MACRO_F1_ATOL
        )
        detail |= {
            "kappa": kappa,
            "macro_f1": macro_f1,
            "expected_constant_macro_f1": expected,
            "modal_predicted_class": modal_class,
            "n_true_classes": n_classes,
            "constant_output_fingerprint": fingerprint,
        }

    return DetectorVerdict(
        name="constant_prediction",
        triggered=bool(modal_fraction >= CONSTANT_MODAL_FRACTION or fingerprint),
        statistic=modal_fraction,
        threshold=CONSTANT_MODAL_FRACTION,
        detail=detail,
    )


# --- 2. rank / covariance collapse ---------------------------------------


def detect_covariance_collapse(
    covariances: Sequence[NDArray[np.floating]],
    epsilon: float,
) -> DetectorVerdict:
    """白化参考塌陷：特征值地板被触发，或条件数爆掉。

    判据直接对着 `alignment.inverse_sqrt_spd` 的实现写：它把特征值截到
    `epsilon * trace/n`。地板一旦命中，白化结果就由 `epsilon` 而非数据决定 ——
    这正是「静默」的形态：不报错，白化矩阵照样返回。
    """
    if epsilon <= 0:
        raise ValueError("epsilon 必须为正")
    if len(covariances) == 0:
        raise ValueError("covariances 为空")

    floor_hits = 0
    total_eigenvalues = 0
    worst_condition = 0.0
    for matrix in covariances:
        covariance = np.asarray(matrix, dtype=np.float64)
        covariance = (covariance + covariance.T) / 2.0
        scale = max(float(np.trace(covariance)) / covariance.shape[0], np.finfo(float).tiny)
        floor = epsilon * scale
        eigenvalues = np.linalg.eigvalsh(covariance)
        floor_hits += int(np.count_nonzero(eigenvalues < floor))
        total_eigenvalues += int(eigenvalues.size)
        smallest = float(max(eigenvalues.min(), floor))
        worst_condition = max(worst_condition, float(eigenvalues.max()) / smallest)

    floor_hit_rate = floor_hits / total_eigenvalues
    return DetectorVerdict(
        name="covariance_collapse",
        triggered=bool(
            floor_hit_rate > COLLAPSE_FLOOR_HIT_RATE or worst_condition > COLLAPSE_CONDITION_NUMBER
        ),
        statistic=floor_hit_rate,
        threshold=COLLAPSE_FLOOR_HIT_RATE,
        detail={
            "n_matrices": len(covariances),
            "floor_hits": floor_hits,
            "n_eigenvalues": total_eigenvalues,
            "floor_hit_rate": floor_hit_rate,
            "worst_condition_number": worst_condition,
            "condition_threshold": COLLAPSE_CONDITION_NUMBER,
            "epsilon": float(epsilon),
        },
    )


# --- 3. reference mismatch -----------------------------------------------


def detect_reference_mismatch(
    train_arm: str,
    train_reference_digest: str,
    predict_reference_digest: str,
    expected_same: bool = True,
) -> DetectorVerdict:
    """训练侧与预测侧用的白化参考不是同一个。

    本项目实际踩的坑：`cli.py` 在两条协议分支下都拿 `bundle.source_reference`，
    而该字段永远是**全局 pooled** 参考 —— 于是即使训练走了 per-subject 臂，
    预测仍按 pooled 白化。不报错、不改 shape、accuracy 照样有值。

    `expected_same=True` 表示这条臂**应当**两侧一致；不一致即失效。
    """
    same = train_reference_digest == predict_reference_digest
    return DetectorVerdict(
        name="reference_mismatch",
        triggered=bool(same != expected_same),
        statistic=None,
        threshold=None,
        detail={
            "train_arm": train_arm,
            "train_reference_digest": train_reference_digest,
            "predict_reference_digest": predict_reference_digest,
            "digests_equal": same,
            "expected_same": expected_same,
        },
    )


# --- 4. adapter state contamination --------------------------------------


def detect_adapter_state_contamination(
    protocol: str,
    digest_before: str,
    digest_after: str,
    observed_count: int,
    source_only_protocols: Sequence[str] = ("P0", "source_only"),
) -> DetectorVerdict:
    """source-only 协议下 adapter 状态被目标数据写脏。

    source-only 的定义就是「不看目标数据」。状态摘要变了、或 `observed_count > 0`，
    都说明目标信息漏进了本该冻结的适配器。
    """
    is_source_only = protocol in source_only_protocols
    changed = digest_before != digest_after
    return DetectorVerdict(
        name="adapter_state_contamination",
        triggered=bool(is_source_only and (changed or observed_count > 0)),
        statistic=float(observed_count),
        threshold=0.0,
        detail={
            "protocol": protocol,
            "is_source_only": is_source_only,
            "digest_changed": changed,
            "observed_count": int(observed_count),
        },
    )


# --- 5. current-sample leakage -------------------------------------------


def detect_current_sample_leakage(
    prediction_with_prior_state: Sequence[int] | NDArray[np.integer],
    prediction_after_observing_current: Sequence[int] | NDArray[np.integer],
) -> DetectorVerdict:
    """当前样本在被预测之前先被 observe 进了适配器状态。

    严格 online 的定义：对第 t 个 trial 的预测只能依赖前 t-1 个 trial 的状态。
    做法是同一条流跑两遍 —— 一遍先 predict 后 observe，一遍先 observe 后 predict；
    两者若有任何一个 trial 不同，说明当前样本泄漏进了自己的预测。
    """
    prior = np.asarray(prediction_with_prior_state)
    after = np.asarray(prediction_after_observing_current)
    if prior.shape != after.shape:
        raise ValueError("两条预测序列长度必须相同")
    if prior.size == 0:
        raise ValueError("预测序列为空")
    n_differ = int(np.count_nonzero(prior != after))
    rate = n_differ / prior.size
    return DetectorVerdict(
        name="current_sample_leakage",
        triggered=bool(n_differ > 0),
        statistic=rate,
        threshold=0.0,
        detail={"n": int(prior.size), "n_differing": n_differ, "differing_rate": rate},
    )


# --- 6. reset / state 错误 ------------------------------------------------


def detect_reset_violation(
    observed_counts_at_session_start: Sequence[int],
) -> DetectorVerdict:
    """会话边界上适配器状态没有被清空。

    每个 session 开头 `observed_count` 必须是 0。不是 0 就说明上一个 session 的
    目标统计量被带进了下一个 session —— 跨会话泄漏，同样不报错。
    """
    counts = [int(c) for c in observed_counts_at_session_start]
    if not counts:
        raise ValueError("session 列表为空")
    violations = [i for i, c in enumerate(counts) if c != 0]
    return DetectorVerdict(
        name="reset_violation",
        triggered=bool(violations),
        statistic=float(len(violations)),
        threshold=0.0,
        detail={
            "n_sessions": len(counts),
            "observed_counts_at_session_start": counts,
            "violating_session_indices": violations,
        },
    )


# --- 汇总 ----------------------------------------------------------------

#: 任务书点名的 6 类，顺序固定，用于报告表头。
DETECTOR_NAMES: tuple[str, ...] = (
    "constant_prediction",
    "covariance_collapse",
    "reference_mismatch",
    "adapter_state_contamination",
    "current_sample_leakage",
    "reset_violation",
)


def frozen_thresholds() -> dict[str, float]:
    """把冻结判据落盘，供结果 JSON 内嵌，事后可核对没被改过。"""
    return {
        "CONSTANT_MODAL_FRACTION": CONSTANT_MODAL_FRACTION,
        "COLLAPSE_CONDITION_NUMBER": COLLAPSE_CONDITION_NUMBER,
        "COLLAPSE_FLOOR_HIT_RATE": COLLAPSE_FLOOR_HIT_RATE,
        "KAPPA_ZERO_ATOL": KAPPA_ZERO_ATOL,
        "MACRO_F1_ATOL": MACRO_F1_ATOL,
    }


def summarise(verdicts: Sequence[DetectorVerdict]) -> dict[str, Any]:
    """把一组检测结论压成可落盘的摘要。"""
    by_name = {verdict.name: verdict.to_dict() for verdict in verdicts}
    return {
        "frozen_thresholds": frozen_thresholds(),
        "n_triggered": sum(1 for verdict in verdicts if verdict.triggered),
        "triggered": sorted(v.name for v in verdicts if v.triggered),
        "verdicts": by_name,
    }
