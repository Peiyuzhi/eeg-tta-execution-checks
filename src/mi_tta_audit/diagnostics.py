"""RQ_Brief §4 的诊断协议 D2 / D4 / D6（D3 / D5 在评分阶段推导，不需要额外跑流）。

每个诊断协议都**故意**违反主协议的某一条，用来量化对应的 protocol optimism。
它们的产物永远单独成表，不与严格主结果混报（RQ_Brief §6 out-of-scope 第 4 条）。

- `D2-current-batch`：同一批 B 个样本共同决定各自的预测（批内前视）。
- `D4-full-target`：用**完整**无标签目标统计量做冻结参考（transductive 上界）。
- `D6-shuffled`：打乱真实 trial 顺序（order optimism）。

`D3-warmup-K` 只是「前 K 个 trial 不计分」，可以直接从 P1 的预测流推导。
`D5-target-oracle-HP` 是「用目标标签选超参数」，从整张网格推导。
两者都不需要新跑流，因此不在本模块。
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from mi_tta_audit.alignment import inverse_sqrt_spd, trial_covariance
from mi_tta_audit.hashing import array_digest, canonical_json_bytes, sha256_bytes
from mi_tta_audit.stream import (
    FeatureStream,
    PredictionRecord,
    Predictor,
    _validate_probabilities,
)

#: D2 的批大小。冻结在此，跑之前声明。
CURRENT_BATCH_SIZE = 16
#: D3 的 warm-up 长度（trial 数）。冻结在此。
WARMUP_K = 20

PROTOCOL_D2 = "D2_current_batch"
PROTOCOL_D4 = "D4_full_target"
PROTOCOL_D6 = "D6_shuffled"


def full_target_reference(stream: FeatureStream) -> NDArray[np.float64]:
    """整个目标流（含未来 trial）的平均协方差 —— 明确的 transductive 上界。"""
    trials = np.asarray(stream.x, dtype=np.float64)
    total: NDArray[np.float64] | None = None
    for trial in trials:
        covariance = trial_covariance(trial)
        total = covariance.copy() if total is None else total + covariance
    if total is None:
        raise ValueError("目标流为空")
    return total / trials.shape[0]


def shuffled_stream(stream: FeatureStream, seed: int) -> FeatureStream:
    """按评估情景 seed **在 session 内部**打乱 trial 顺序，session 块本身保持原位。

    ⚠️ 这里的 seed 是**评估情景 seed**，与训练 seed 分离（任务书要求）。

    ⚠️ 2026-07-27 修正（v1 → v2）：v1 用的是**全局**置换，会把两个 session 的 trial
    互相穿插。stream runner 一见 session 变化就 `adapter.reset()`，于是全局置换下
    适配器几乎每条 trial 都被清空 —— 测到的是「reset 频率」而不是「顺序效应」。
    v1 的产物保留在 `predictions_grid_2026-07-27/`，结论已作废，见 P0_REPORT。
    """
    sessions = list(stream.sessions)
    generator = np.random.default_rng(seed)
    order_list: list[int] = []
    for session in dict.fromkeys(sessions):
        indices = np.asarray([i for i, s in enumerate(sessions) if s == session])
        order_list.extend(int(i) for i in generator.permutation(indices))
    order = np.asarray(order_list)
    return replace(
        stream,
        x=np.asarray(stream.x)[order],
        trial_ids=tuple(stream.trial_ids[i] for i in order),
        sessions=tuple(stream.sessions[i] for i in order),
        runs=tuple(stream.runs[i] for i in order),
        trial_in_runs=tuple(int(stream.trial_in_runs[i]) for i in order),
        event_samples=tuple(int(stream.event_samples[i]) for i in order),
        original_trial_in_runs=(
            None
            if stream.original_trial_in_runs is None
            else tuple(int(stream.original_trial_in_runs[i]) for i in order)
        ),
    )


class _BlockWhitener:
    """D2 专用：把 trial 分块，块内所有 trial 共用同一个「块内平均协方差」参考。

    这是**前视**：第 t 个 trial 的参考里含 t+1..t+B-1 的信息。刻意如此 ——
    D2 的全部意义就是量化这种批内前视值多少准确率。
    """

    def __init__(self, whiteners: list[NDArray[np.float64]], block_of: list[int]) -> None:
        self._whiteners = whiteners
        self._block_of = block_of

    def whitener_for(self, index: int) -> NDArray[np.float64]:
        return self._whiteners[self._block_of[index]]

    def digest(self) -> str:
        payload = {
            "adapter": "BlockTransductiveAlignment:v1",
            "block_size": CURRENT_BATCH_SIZE,
            "whiteners": [array_digest(w) for w in self._whiteners],
        }
        return sha256_bytes(canonical_json_bytes(payload))


def _build_block_whitener(stream: FeatureStream, epsilon: float) -> _BlockWhitener:
    trials = np.asarray(stream.x, dtype=np.float64)
    sessions = np.asarray(stream.sessions)
    whiteners: list[NDArray[np.float64]] = []
    block_of = [0] * len(trials)
    for session in dict.fromkeys(sessions.tolist()):
        indices = [i for i, s in enumerate(sessions.tolist()) if s == session]
        for start in range(0, len(indices), CURRENT_BATCH_SIZE):
            block = indices[start : start + CURRENT_BATCH_SIZE]
            total: NDArray[np.float64] | None = None
            for i in block:
                covariance = trial_covariance(trials[i])
                total = covariance.copy() if total is None else total + covariance
            assert total is not None
            whiteners.append(inverse_sqrt_spd(total / len(block), epsilon))
            for i in block:
                block_of[i] = len(whiteners) - 1
    return _BlockWhitener(whiteners, block_of)


def run_current_batch_stream(
    stream: FeatureStream, predictor: Predictor, epsilon: float
) -> list[PredictionRecord]:
    """D2：块内 B 个样本共同决定块内每个样本的预测。

    不走 `run_prediction_stream` 是**故意**的：那个 runner 的不变量之一是
    「transform 不得改变持久状态」，而 D2 的前视本来就违反 prequential 定义。
    与其在被审计的 runner 里开后门，不如把违规写成独立的一条路径。
    """
    blocks = _build_block_whitener(stream, epsilon)
    digest = blocks.digest()
    records: list[PredictionRecord] = []
    previous_session: str | None = None
    for index, x in enumerate(np.asarray(stream.x, dtype=np.float64)):
        session = stream.sessions[index]
        reset = session != previous_session
        previous_session = session
        transformed = blocks.whitener_for(index) @ x
        probabilities = _validate_probabilities(predictor.predict_proba(transformed))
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
                protocol=PROTOCOL_D2,
                prediction=int(np.argmax(probabilities)),
                probabilities=tuple(float(value) for value in probabilities),
                predictor_digest=predictor.state_digest,
                adapter_digest_at_prediction=digest,
                adapter_digest_after_update=digest,
                observed_count_at_prediction=CURRENT_BATCH_SIZE,
                observed_count_after_update=CURRENT_BATCH_SIZE,
                reset_before_prediction=reset,
                event_order=("observe_whole_batch", "predict_recorded"),
            )
        )
    return records


def relabel(records: list[PredictionRecord], protocol: str) -> list[PredictionRecord]:
    """把记录里的 protocol 字段改写成诊断协议名（D4 / D6 复用主 runner 时用）。"""
    return [replace(record, protocol=protocol) for record in records]


__all__ = [
    "CURRENT_BATCH_SIZE",
    "PROTOCOL_D2",
    "PROTOCOL_D4",
    "PROTOCOL_D6",
    "WARMUP_K",
    "full_target_reference",
    "relabel",
    "run_current_batch_stream",
    "shuffled_stream",
]
