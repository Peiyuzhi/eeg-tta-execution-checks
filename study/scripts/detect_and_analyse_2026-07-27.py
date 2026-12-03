"""对 `protocol_grid_2026-07-27.json` 的每个 cell 跑 6 类检测器，并做全部下游分析。

## 本脚本回答的问题

1. 6 类检测器在整张网格上分别触发在哪些 cell？（机器可读）
2. **检测器在不看标签的前提下**能否预判退化？—— 列联表 + 敏感度/特异度。
3. `cli.py:124/127` 的 reference mismatch 有没有被抓到？（摘要级硬证据）
4. 错误实现是否改变**方法排名**、负迁移率或科学结论？
5. prefix curve / 最差被试 / 资源成本 / 统计 CI。
6. D3-warmup-K 与 D5-target-oracle-HP（从网格推导，无需新跑流）。

统计单位一律是**独立被试**（9 个 outer target），不把 cell 或 seed 当独立 N。

用法::

    PYTHONPATH=src .venv/bin/python scripts/detect_and_analyse_2026-07-27.py
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    recall_score,
)

from mi_tta_audit.alignment import trial_covariance
from mi_tta_audit.detectors import (
    detect_adapter_state_contamination,
    detect_constant_prediction,
    detect_covariance_collapse,
    detect_current_sample_leakage,
    detect_reference_mismatch,
    detect_reset_violation,
    frozen_thresholds,
    summarise,
)
from mi_tta_audit.diagnostics import WARMUP_K, full_target_reference
from mi_tta_audit.io import load_feature_stream
from mi_tta_audit.model import _source_reference
from mi_tta_audit.operators import (
    PROTOCOL_TARGET_INFO,
    cli_predict_reference,
    matched_predict_reference,
    negative_adaptation,
)

BASE = Path(__file__).resolve().parents[1]
VERSION = "v2"
GRID = BASE / f"artifacts/metrics/protocol_grid_2026-07-27_{VERSION}.json"
OUT = BASE / f"artifacts/detectors/detector_report_2026-07-27_{VERSION}.json"
EPSILON = 1e-7
BOOTSTRAP_SEED = 20260727
BOOTSTRAP_REPS = 10000
#: 退化的事后判据（与 RUNNABLE_GATE 第 9 项同一把尺子）。
DEGENERATE_MIN_RECALL = 0.10
MAIN_PROTOCOLS = ("P0_source", "P1_strict_past_ea", "D1_current_sample_ea")


# --- 基础读取 -------------------------------------------------------------


def load_labels(target: int) -> tuple[list[str], np.ndarray, np.ndarray]:
    vault = np.load(BASE / f"data/labels/sub-{target:02d}.npz")
    return (
        [str(t) for t in vault["trial_ids"]],
        np.asarray(vault["labels"], dtype=int),
        np.asarray(vault["score_eligible"], dtype=bool),
    )


def load_predictions(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def scored_pair(rows: list[dict[str, Any]], target: int) -> tuple[np.ndarray, np.ndarray]:
    trial_ids, labels, eligible = load_labels(target)
    by_id = {str(r["trial_id"]): int(r["prediction"]) for r in rows}
    y_pred = np.asarray([by_id[t] for t in trial_ids], dtype=int)
    return labels[eligible], y_pred[eligible]


def cell_metrics(rows: list[dict[str, Any]], target: int) -> dict[str, Any]:
    y_true, y_pred = scored_pair(rows, target)
    per_class = recall_score(y_true, y_pred, average=None, labels=[0, 1])
    return {
        "n_scored": int(y_true.size),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "recall_c0": float(per_class[0]),
        "recall_c1": float(per_class[1]),
        "distinct_predictions": sorted(set(int(v) for v in y_pred.tolist())),
        "is_degenerate": bool(
            len(set(y_pred.tolist())) < 2 or per_class.min() < DEGENERATE_MIN_RECALL
        ),
    }


# --- 6 类检测器 -----------------------------------------------------------


def all_references(target: int) -> list[np.ndarray]:
    """本网格对该 target 用到的**全部**白化参考。

    包含三种：混池 source 参考（P0 与 P1/D1 首 trial 回退用）、每个 session 的目标平均
    协方差（P1/D1 的 running 参考收敛值）、完整目标参考（D4）。
    ⚠️ 因此 `covariance_collapse` 的结论是 **target 级**而非 cell 级 —— 报告时按 target 读。
    """
    stream = load_feature_stream(BASE / f"data/features/sub-{target:02d}.npz")
    trials = np.asarray(stream.x, dtype=np.float64)
    sources = tuple(s for s in range(1, 10) if s != target)
    pooled, _ = _source_reference(BASE / "data/features", BASE / "data/labels", sources)
    references: list[np.ndarray] = [pooled, full_target_reference(stream)]
    for session in dict.fromkeys(stream.sessions):
        indices = [i for i, s in enumerate(stream.sessions) if s == session]
        total = None
        for i in indices:
            covariance = trial_covariance(trials[i])
            total = covariance.copy() if total is None else total + covariance
        assert total is not None
        references.append(total / len(indices))
    return references


#: `reset_violation` 只对「先预测后 observe」的协议有定义。
#: D1 在预测前刻意先 observe 当前样本，session 首 trial 的 observed_count 必然是 1；
#: 扣掉这 1 才是「上个 session 有没有残留」。D2/D4 的 observed_count 是构造常量，不适用。
RESET_OFFSET = {
    "P0_source": 0,
    "P1_strict_past_ea": 0,
    "D6_shuffled": 0,
    "D1_current_sample_ea": 1,
}


def run_detectors(
    row: dict[str, Any],
    rows_pred: list[dict[str, Any]],
    metrics: dict[str, Any],
    prescribed_digest: str,
    leakage_partner: list[dict[str, Any]] | None,
    references: list[np.ndarray],
) -> dict[str, Any]:
    target = int(row["outer_target"])
    protocol = str(row["protocol"])
    y_true, y_pred = scored_pair(rows_pred, target)

    verdicts = [
        detect_constant_prediction(y_pred, y_true),
        detect_covariance_collapse(references, EPSILON),
        detect_reference_mismatch(
            train_arm=str(row["alignment_arm"]),
            train_reference_digest=prescribed_digest,
            predict_reference_digest=str(row["predict_reference_digest"]),
            expected_same=True,
        ),
        detect_adapter_state_contamination(
            protocol="P0" if protocol in ("P0_source", "D4_full_target") else protocol,
            digest_before=str(rows_pred[0]["adapter_digest_at_prediction"]),
            digest_after=str(rows_pred[-1]["adapter_digest_after_update"]),
            observed_count=int(rows_pred[-1]["observed_count_after_update"]),
        ),
    ]
    not_applicable: list[str] = []
    if protocol in RESET_OFFSET:
        offset = RESET_OFFSET[protocol]
        verdicts.append(
            detect_reset_violation(
                [
                    int(r["observed_count_at_prediction"]) - offset
                    for r in rows_pred
                    if bool(r["reset_before_prediction"])
                ]
            )
        )
    else:
        not_applicable.append("reset_violation")
    if leakage_partner is not None:
        by_id_prior = {str(r["trial_id"]): int(r["prediction"]) for r in rows_pred}
        by_id_after = {str(r["trial_id"]): int(r["prediction"]) for r in leakage_partner}
        keys = sorted(by_id_prior)
        verdicts.append(
            detect_current_sample_leakage(
                [by_id_prior[k] for k in keys], [by_id_after[k] for k in keys]
            )
        )
    else:
        not_applicable.append("current_sample_leakage")

    summary = summarise(verdicts)
    summary["not_applicable"] = not_applicable
    # 符号级失配检测：摘要级只能比「两个具体矩阵」，抓不到 pooled 臂 × P1/D1
    # （那里预测侧参考是 running 目标协方差，运行时才存在，没有落盘摘要）。
    # 符号级对每一格都有定义，因此它是**主检测器**；摘要级是针对 P0 的硬证据。
    if protocol in PROTOCOL_TARGET_INFO:
        symbolic = detect_reference_mismatch(
            train_arm=str(row["alignment_arm"]),
            train_reference_digest=matched_predict_reference(
                str(row["operator"]), PROTOCOL_TARGET_INFO[protocol]
            ),
            predict_reference_digest=cli_predict_reference(protocol),
            expected_same=True,
        )
        summary["reference_mismatch_symbolic"] = symbolic.to_dict()
    else:
        summary["reference_mismatch_symbolic"] = None
    summary["symbolic_reference_check"] = {
        "cli_actual": cli_predict_reference(protocol) if protocol in PROTOCOL_TARGET_INFO else None,
        "semantically_matched": (
            matched_predict_reference(
                str(row["operator"]), PROTOCOL_TARGET_INFO.get(protocol, "full")
            )
            if protocol in PROTOCOL_TARGET_INFO
            else None
        ),
    }
    summary["observed_degenerate"] = metrics["is_degenerate"]
    return summary


# --- 统计 -----------------------------------------------------------------


def rank_biserial(deltas: np.ndarray) -> float:
    nonzero = deltas[deltas != 0.0]
    if nonzero.size == 0:
        return 0.0
    ranks = np.argsort(np.argsort(np.abs(nonzero))) + 1.0
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    return (positive - negative) / (positive + negative)


def bootstrap_ci(deltas: np.ndarray, reps: int = BOOTSTRAP_REPS) -> tuple[float, float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = deltas.size
    medians = np.median(rng.choice(deltas, size=(reps, n), replace=True), axis=1)
    return float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5))


def paired_test(name: str, a: list[float], b: list[float]) -> dict[str, Any]:
    """被试级配对比较。N = 9 个独立 outer target，绝不把 cell 当独立样本。"""
    deltas = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.allclose(deltas, 0.0):
        p_value = 1.0
    else:
        p_value = float(wilcoxon(deltas, alternative="two-sided", zero_method="wilcox").pvalue)
    low, high = bootstrap_ci(deltas)
    return {
        "comparison": name,
        "n_subjects": int(deltas.size),
        "median_delta": float(np.median(deltas)),
        "mean_delta": float(deltas.mean()),
        "wilcoxon_p": p_value,
        "rank_biserial": rank_biserial(deltas),
        "bootstrap_median_ci95": [low, high],
        "n_same_direction": int(np.count_nonzero(deltas > 0)),
        "worst_subject_delta": float(deltas.min()),
    }


def holm(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    order = sorted(range(len(results)), key=lambda i: results[i]["wilcoxon_p"])
    m = len(results)
    previous = 0.0
    for rank, index in enumerate(order):
        adjusted = min(1.0, (m - rank) * results[index]["wilcoxon_p"])
        adjusted = max(adjusted, previous)
        previous = adjusted
        results[index]["holm_adjusted_p"] = adjusted
        results[index]["holm_significant_at_0.05"] = bool(adjusted < 0.05)
    return results


# --- prefix curve / 资源 --------------------------------------------------


def prefix_curve(rows_pred: list[dict[str, Any]], target: int) -> dict[str, float | None]:
    """按 logical_step 排序后的前缀准确率。前缀太短时 balanced accuracy 无定义，故用 accuracy。"""
    trial_ids, labels, eligible = load_labels(target)
    label_by_id = dict(zip(trial_ids, labels.tolist(), strict=True))
    eligible_by_id = dict(zip(trial_ids, eligible.tolist(), strict=True))
    ordered = sorted(rows_pred, key=lambda r: int(r["logical_step"]))
    correct: list[int] = []
    for record in ordered:
        trial_id = str(record["trial_id"])
        if not eligible_by_id[trial_id]:
            continue
        correct.append(int(int(record["prediction"]) == label_by_id[trial_id]))
    curve: dict[str, float | None] = {}
    for k in (1, 5, 10, 20):
        curve[f"prefix_{k}_accuracy"] = float(np.mean(correct[:k])) if len(correct) >= k else None
    quarter = max(1, len(correct) // 4)
    curve["prefix_25pct_accuracy"] = float(np.mean(correct[:quarter]))
    curve["n_scored_in_stream"] = float(len(correct))
    return curve


def warmup_k_metrics(rows_pred: list[dict[str, Any]], target: int, k: int) -> dict[str, Any]:
    """D3：丢掉前 k 个 trial 再计分（unsupervised calibration optimism）。"""
    trial_ids, labels, eligible = load_labels(target)
    label_by_id = dict(zip(trial_ids, labels.tolist(), strict=True))
    eligible_by_id = dict(zip(trial_ids, eligible.tolist(), strict=True))
    ordered = sorted(rows_pred, key=lambda r: int(r["logical_step"]))[k:]
    y_true = [
        label_by_id[str(r["trial_id"])] for r in ordered if eligible_by_id[str(r["trial_id"])]
    ]
    y_pred = [int(r["prediction"]) for r in ordered if eligible_by_id[str(r["trial_id"])]]
    return {
        "warmup_k": k,
        "n_scored": len(y_true),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


# --- 主流程 ---------------------------------------------------------------


def main() -> int:
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    prescribed = {
        (str(c["alignment_arm"]), int(c["outer_target"])): str(
            c["prescribed_train_reference_digest"]
        )
        for c in grid["cross_arm_reference_check"]
    }
    references_cache: dict[int, list[np.ndarray]] = {}

    predictions_cache: dict[tuple[str, str, int, str], list[dict[str, Any]]] = {}
    for row in grid["rows"]:
        key = (
            str(row["backbone"]),
            str(row["alignment_arm"]),
            int(row["outer_target"]),
            str(row["protocol"]),
        )
        predictions_cache[key] = load_predictions(Path(row["predictions"]))

    cells: list[dict[str, Any]] = []
    for row in grid["rows"]:
        backbone = str(row["backbone"])
        arm = str(row["alignment_arm"])
        target = int(row["outer_target"])
        protocol = str(row["protocol"])
        rows_pred = predictions_cache[(backbone, arm, target, protocol)]
        metrics = cell_metrics(rows_pred, target)
        if target not in references_cache:
            references_cache[target] = all_references(target)
        partner = (
            predictions_cache.get((backbone, arm, target, "D1_current_sample_ea"))
            if protocol == "P1_strict_past_ea"
            else None
        )
        detectors = run_detectors(
            row,
            rows_pred,
            metrics,
            prescribed[(arm, target)],
            partner,
            references_cache[target],
        )
        cells.append(
            {
                **{
                    k: row[k]
                    for k in (
                        "backbone",
                        "path",
                        "alignment_arm",
                        "operator",
                        "outer_target",
                        "protocol",
                        "train_seed",
                        "scenario_seed",
                        "train_seconds",
                        "predict_seconds",
                        "checkpoint_state_sha256",
                        "predict_reference_digest",
                    )
                },
                "metrics": metrics,
                "detectors": detectors,
                "prefix_curve": prefix_curve(rows_pred, target),
            }
        )

    # --- 检测器 vs 实际退化的列联表（只在有语义定义的三个主协议上）---
    contingency = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    contingency_rows: list[dict[str, Any]] = []
    for cell in cells:
        if cell["protocol"] not in MAIN_PROTOCOLS:
            continue
        symbolic = cell["detectors"]["reference_mismatch_symbolic"]
        triggered = bool(symbolic["triggered"])
        digest_triggered = bool(
            cell["detectors"]["verdicts"]["reference_mismatch"]["triggered"]
        )
        degenerate = bool(cell["metrics"]["is_degenerate"])
        bucket = (
            "tp"
            if triggered and degenerate
            else ("fp" if triggered else ("fn" if degenerate else "tn"))
        )
        contingency[bucket] += 1
        contingency_rows.append(
            {
                "backbone": cell["backbone"],
                "operator": cell["operator"],
                "outer_target": cell["outer_target"],
                "protocol": cell["protocol"],
                "reference_mismatch_symbolic_triggered": triggered,
                "reference_mismatch_digest_triggered": digest_triggered,
                "observed_degenerate": degenerate,
                "bucket": bucket,
                "balanced_accuracy": cell["metrics"]["balanced_accuracy"],
            }
        )
    tp, fp, fn, tn = (contingency[k] for k in ("tp", "fp", "fn", "tn"))
    contingency_summary = {
        **contingency,
        "n": tp + fp + fn + tn,
        "sensitivity": (tp / (tp + fn)) if (tp + fn) else None,
        "specificity": (tn / (tn + fp)) if (tn + fp) else None,
        "detector_used": "reference_mismatch_symbolic (对每一格都有定义)",
        "note": (
            "检测器是**不看标签**的：只比较训练侧算子规定的参考类型与预测侧实际使用的参考类型。"
            "退化与否是事后用标签算的。fn=检测器漏报，fp=失配但没退化（失配不必然退化）。"
        ),
    }

    # --- 排名是否被错误实现改变 ---
    by_key: dict[tuple[str, str, str], dict[int, float]] = defaultdict(dict)
    for cell in cells:
        by_key[(cell["backbone"], cell["protocol"], cell["operator"])][cell["outer_target"]] = cell[
            "metrics"
        ]["balanced_accuracy"]
    rankings: list[dict[str, Any]] = []
    for backbone in sorted({c["backbone"] for c in cells}):
        for protocol in sorted({c["protocol"] for c in cells}):
            scores = {
                operator: by_key[(backbone, protocol, operator)]
                for operator in ("ea_pooled", "ea_per_subject", "no_alignment")
                if by_key[(backbone, protocol, operator)]
            }
            if len(scores) < 2:
                continue
            medians = {
                operator: statistics.median(values.values()) for operator, values in scores.items()
            }
            rankings.append(
                {
                    "backbone": backbone,
                    "protocol": protocol,
                    "median_balanced_accuracy": medians,
                    "ranking_best_first": sorted(medians, key=lambda k: -medians[k]),
                }
            )

    # --- 负迁移率：失配 comparator vs 语义匹配 comparator ---
    negative_rows: list[dict[str, Any]] = []
    for backbone in sorted({c["backbone"] for c in cells}):
        for protocol in ("P1_strict_past_ea", "D1_current_sample_ea"):
            method = by_key[(backbone, protocol, "ea_per_subject")]
            if not method:
                continue
            targets = sorted(method)
            mismatched = by_key[(backbone, "P0_source", "ea_per_subject")]
            matched = by_key[(backbone, "P0_source", "ea_pooled")]
            negative_rows.append(
                {
                    "backbone": backbone,
                    "protocol": protocol,
                    "comparator": "P0 of the SAME per-subject arm (reference-MISMATCHED)",
                    **negative_adaptation(
                        [method[t] for t in targets], [mismatched[t] for t in targets]
                    ),
                }
            )
            negative_rows.append(
                {
                    "backbone": backbone,
                    "protocol": protocol,
                    "comparator": "P0 of the pooled arm (self-consistent source-only)",
                    **negative_adaptation(
                        [method[t] for t in targets], [matched[t] for t in targets]
                    ),
                }
            )

    # --- 统计（被试级配对）---
    tests: list[dict[str, Any]] = []
    for backbone in sorted({c["backbone"] for c in cells}):
        targets = sorted(by_key[(backbone, "P1_strict_past_ea", "ea_per_subject")])
        pairs = [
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
        ]
        for name, left, right in pairs:
            left_scores = by_key[(backbone, left[0], left[1])]
            right_scores = by_key[(backbone, right[0], right[1])]
            if not left_scores or not right_scores:
                continue
            tests.append(
                {
                    "backbone": backbone,
                    **paired_test(
                        name,
                        [left_scores[t] for t in targets],
                        [right_scores[t] for t in targets],
                    ),
                }
            )
    tests = holm(tests)

    # --- D3 / D5（从网格推导）---
    d3 = []
    for cell in cells:
        if cell["protocol"] != "P1_strict_past_ea":
            continue
        rows_pred = predictions_cache[
            (cell["backbone"], cell["alignment_arm"], cell["outer_target"], cell["protocol"])
        ]
        d3.append(
            {
                "backbone": cell["backbone"],
                "operator": cell["operator"],
                "outer_target": cell["outer_target"],
                "no_warmup_balanced_accuracy": cell["metrics"]["balanced_accuracy"],
                **warmup_k_metrics(rows_pred, cell["outer_target"], WARMUP_K),
            }
        )
    d5 = []
    for backbone in sorted({c["backbone"] for c in cells}):
        for protocol in MAIN_PROTOCOLS:
            per_target_oracle, per_target_default = [], []
            chosen = []
            for target in range(1, 10):
                candidates = {
                    operator: by_key[(backbone, protocol, operator)].get(target)
                    for operator in ("ea_pooled", "ea_per_subject", "no_alignment")
                }
                candidates = {k: v for k, v in candidates.items() if v is not None}
                if not candidates:
                    continue
                best = max(candidates, key=lambda k: candidates[k])
                chosen.append(best)
                per_target_oracle.append(candidates[best])
                per_target_default.append(candidates["ea_pooled"])
            if not per_target_oracle:
                continue
            d5.append(
                {
                    "backbone": backbone,
                    "protocol": protocol,
                    "default_operator": "ea_pooled (2026-07-23 归档默认)",
                    "oracle_choice_per_target": chosen,
                    "median_oracle": statistics.median(per_target_oracle),
                    "median_default": statistics.median(per_target_default),
                    "selection_optimism_median": statistics.median(per_target_oracle)
                    - statistics.median(per_target_default),
                }
            )

    worst_subject = []
    for backbone in sorted({c["backbone"] for c in cells}):
        for protocol in MAIN_PROTOCOLS:
            for operator in ("ea_pooled", "ea_per_subject", "no_alignment"):
                scores = by_key[(backbone, protocol, operator)]
                if not scores:
                    continue
                worst = min(scores, key=lambda k: scores[k])
                worst_subject.append(
                    {
                        "backbone": backbone,
                        "protocol": protocol,
                        "operator": operator,
                        "worst_target": worst,
                        "worst_balanced_accuracy": scores[worst],
                        "median_balanced_accuracy": statistics.median(scores.values()),
                    }
                )

    resource = {
        "total_train_seconds": sum(
            float(cell["train_seconds"]) for cell in cells if cell["protocol"] == "P0_source"
        ),
        "total_predict_seconds": sum(float(cell["predict_seconds"]) for cell in cells),
        "n_cells": len(cells),
        "device": grid["device"],
        "peak_rss_bytes_at_grid_end": grid["peak_rss_bytes"],
        "n_forward_passes_per_cell": 288,
    }

    payload = {
        "run": "detector sweep + downstream analysis",
        "date": "2026-07-27",
        "source_grid": str(GRID),
        "frozen_thresholds": frozen_thresholds(),
        "statistical_unit": (
            "independent outer-target subject (N=9); cells/seeds are NOT independent"
        ),
        "bootstrap": {"seed": BOOTSTRAP_SEED, "reps": BOOTSTRAP_REPS},
        "degenerate_criterion": {
            "single_class_prediction": True,
            "min_per_class_recall": DEGENERATE_MIN_RECALL,
        },
        "reference_mismatch_contingency": contingency_summary,
        "reference_mismatch_contingency_rows": contingency_rows,
        "rankings": rankings,
        "negative_adaptation": negative_rows,
        "paired_tests_holm_corrected": tests,
        "d3_warmup": d3,
        "d5_target_oracle_selection": d5,
        "worst_subject": worst_subject,
        "resource_cost": resource,
        "not_run_protocols": grid["not_run_protocols"],
        "cells": cells,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")

    print("=== reference_mismatch 检测器 vs 实测退化（三个主协议, 两个 backbone）===")
    print(f"  {contingency_summary}")
    print("\n=== 各协议下三个算子的排名（中位 balanced accuracy）===")
    for entry in rankings:
        print(
            f"  {entry['backbone']:<22}{entry['protocol']:<22}"
            f"{' > '.join(entry['ranking_best_first'])}"
        )
    print("\n=== 被试级配对检验（Holm 校正后）===")
    for test in tests:
        print(
            f"  {test['backbone']:<22}{test['comparison']:<52}"
            f"median Δ={test['median_delta']!r}  p={test['wilcoxon_p']!r}  "
            f"holm={test['holm_adjusted_p']!r}  rb={test['rank_biserial']!r}"
        )
    print(f"\n写入 {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
