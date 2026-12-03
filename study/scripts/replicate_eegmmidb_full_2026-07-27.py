"""EEGMMIDB **全队列**（磁盘实况 38 被试）复制线 —— 只改 N，分析计划一字不动。

## 为什么重跑

N=9 时精确 Wilcoxon 的最小可能 p 是 `2/2**9 = 0.00390625`；14 个检验的 Holm 族
把它乘 14 ⇒ `0.0546875 > 0.05`。**无论效应多大，该协议在数学上都不可能显著。**
这是**仪器/协议缺陷**，不是科学结论。N ≥ 15 即可解除：`2/2**15 × 14 = 8.5e-4 < 0.05`。

原因是实现限制而非设计选择：`model.train_source_model` 与
`backbone_ts.train_tangent_space_model` 曾把被试池写死成 `range(1, 10)`。
2026-07-27 已改为 `subject_pool` 参数（默认仍是 BNCI 的 1..9，既有行为逐位不变）。

## 严格保持不变的东西（不许为换显著性而动）

- 检验族仍是**同样 14 个**（7 个比较 × 2 个 backbone），逐字来自
  `scripts/detect_and_analyse_2026-07-27.py`（mtime 2026-07-27 22:52:53，
  早于主网格产物 23:09:15 与检测器报告 23:27:02 ⇒ 写在看结果之前）。
- 统计量不变：paired Wilcoxon（exact, zero_method="wilcox"）+ rank-biserial +
  bootstrap 中位 CI（seed 20260727，10000 次）+ Holm。
- 检测器阈值不变（`detectors.frozen_thresholds()`）。
- 退化判据不变（单类预测 或 任一类 recall < 0.10）。
- 训练 seed 20260716 / 评估情景 seed 20260727 仍然分离。
- 协议集合不变：P0/P1/D1 + D2/D4/D6。

## 必须披露

**9 被试的中间结果已经被查看过**（`replication_eegmmidb_2026-07-27.json`，保留不删）。
本次扩队列的动机是「发现协议在 N=9 下结构性无功效」，不是「9 个不显著所以加人」——
但动机不改变事实，因此这条披露写进产物 JSON 与 P0_REPORT，缺一不可。

用法::

    PYTHONPATH=src .venv/bin/python scripts/replicate_eegmmidb_full_2026-07-27.py
"""

from __future__ import annotations

import importlib.util
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    recall_score,
)

from mi_tta_audit.alignment import FrozenEuclideanAlignment
from mi_tta_audit.backbone_ts import (
    FrozenTangentSpacePredictor,
    predict_adapter,
    train_tangent_space_model,
)
from mi_tta_audit.detectors import (
    detect_constant_prediction,
    detect_reference_mismatch,
    frozen_thresholds,
)
from mi_tta_audit.diagnostics import (
    PROTOCOL_D2,
    PROTOCOL_D4,
    PROTOCOL_D6,
    full_target_reference,
    relabel,
    run_current_batch_stream,
    shuffled_stream,
)
from mi_tta_audit.io import load_feature_stream, load_label_vault
from mi_tta_audit.model import FrozenMDMPredictor, load_source_model, train_source_model
from mi_tta_audit.operators import (
    ARM_TO_OPERATOR,
    PROTOCOL_TARGET_INFO,
    cli_predict_reference,
    matched_predict_reference,
)
from mi_tta_audit.stream import ProtocolTiming, run_prediction_stream

BASE = Path(__file__).resolve().parents[1]
FEATURES = BASE / "data/features_eegmmidb_full"
LABELS = BASE / "data/labels_eegmmidb_full"
OUT = BASE / "artifacts/metrics/replication_eegmmidb_full_2026-07-27.json"
CKPT = BASE / "artifacts/checkpoints"

TRAIN_SEED = 20260716
SCENARIO_SEED = 20260727
EPSILON = 1e-7
ARMS = ("global", "per-subject", "none")
PROTOCOLS = (
    "P0_source",
    "P1_strict_past_ea",
    "D1_current_sample_ea",
    PROTOCOL_D2,
    PROTOCOL_D4,
    PROTOCOL_D6,
)
DEGENERATE_MIN_RECALL = 0.10
MAIN_PROTOCOLS = ("P0_source", "P1_strict_past_ea", "D1_current_sample_ea")

#: 与主实验**逐字相同**的 7 个比较；× 2 backbone = 14 个检验的 Holm 族。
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


def _load_stats_module() -> Any:
    """从主分析脚本导入统计函数本体 —— 不重写，避免出现『第二套统计』。"""
    path = BASE / "scripts/detect_and_analyse_2026-07-27.py"
    spec = importlib.util.spec_from_file_location("detect_and_analyse_20260727", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def subjects_on_disk() -> tuple[int, ...]:
    return tuple(sorted(int(p.stem.split("-")[1]) for p in FEATURES.glob("sub-*.npz")))


def cell_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    per_class = recall_score(y_true, y_pred, average=None, labels=[0, 1], zero_division=0)
    return {
        "n_scored": int(y_true.size),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred, labels=[0, 1])),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_c0": float(per_class[0]),
        "recall_c1": float(per_class[1]),
        "distinct_predictions": sorted(set(int(v) for v in y_pred.tolist())),
        "is_degenerate": bool(
            len(set(y_pred.tolist())) < 2 or float(per_class.min()) < DEGENERATE_MIN_RECALL
        ),
    }


def run_stream(predictor: Any, stream: Any, reference: np.ndarray, protocol: str) -> list[Any]:
    if protocol == PROTOCOL_D2:
        return run_current_batch_stream(stream, predictor, EPSILON)
    if protocol == PROTOCOL_D4:
        adapter = FrozenEuclideanAlignment(full_target_reference(stream), epsilon=EPSILON)
        return relabel(
            run_prediction_stream(stream, predictor, adapter, ProtocolTiming.SOURCE_ONLY),
            PROTOCOL_D4,
        )
    if protocol == PROTOCOL_D6:
        shuffled = shuffled_stream(stream, SCENARIO_SEED)
        adapter = predict_adapter(ProtocolTiming.STRICT_PAST_ONLY, reference, EPSILON)
        return relabel(
            run_prediction_stream(shuffled, predictor, adapter, ProtocolTiming.STRICT_PAST_ONLY),
            PROTOCOL_D6,
        )
    timing = ProtocolTiming(protocol)
    return run_prediction_stream(
        stream, predictor, predict_adapter(timing, reference, EPSILON), timing
    )


def main() -> int:
    if not FEATURES.is_dir():
        print(f"NOT_AVAILABLE: {FEATURES} 不存在 ⇒ 先跑 prepare_eegmmidb_2026-07-27.py --all")
        return 1
    stats = _load_stats_module()
    pool = subjects_on_disk()
    if len(pool) < 3:
        print(f"NOT_AVAILABLE: 只有 {len(pool)} 个被试")
        return 1
    started = time.perf_counter()
    process = psutil.Process()
    rows: list[dict[str, Any]] = []

    for arm in ARMS:
        for target in pool:
            checkpoint = CKPT / f"eegfull_{arm}_target-{target:02d}.joblib"
            mdm_start = time.perf_counter()
            provenance = train_source_model(
                feature_dir=FEATURES,
                label_dir=LABELS,
                target_subject=target,
                seed=TRAIN_SEED,
                output=checkpoint,
                alignment=arm,
                subject_pool=pool,
            )
            mdm_seconds = time.perf_counter() - mdm_start
            bundle = load_source_model(checkpoint)

            ts_start = time.perf_counter()
            ts_bundle = train_tangent_space_model(
                FEATURES, LABELS, target, TRAIN_SEED, arm, subject_pool=pool
            )
            ts_seconds = time.perf_counter() - ts_start

            stream = load_feature_stream(FEATURES / f"sub-{target:02d}.npz")
            vault = load_label_vault(LABELS / f"sub-{target:02d}.npz")
            mask = np.asarray(vault.score_eligible, dtype=bool)
            y_true = np.asarray(vault.labels, dtype=int)[mask]

            backbones = [
                (
                    "mdm_lwf_riemann",
                    FrozenMDMPredictor(bundle),
                    bundle.source_reference,
                    mdm_seconds,
                ),
                (
                    "tangentspace_logreg",
                    FrozenTangentSpacePredictor(ts_bundle),
                    ts_bundle.source_reference,
                    ts_seconds,
                ),
            ]
            for backbone, predictor, reference, train_seconds in backbones:
                for protocol in PROTOCOLS:
                    predict_start = time.perf_counter()
                    records = run_stream(predictor, stream, reference, protocol)
                    by_id = {r.trial_id: r.prediction for r in records}
                    y_pred = np.asarray([by_id[t] for t in vault.trial_ids], dtype=int)[mask]
                    metrics = cell_metrics(y_true, y_pred)
                    symbolic = (
                        detect_reference_mismatch(
                            train_arm=arm,
                            train_reference_digest=matched_predict_reference(
                                ARM_TO_OPERATOR[arm], PROTOCOL_TARGET_INFO[protocol]
                            ),
                            predict_reference_digest=cli_predict_reference(protocol),
                            expected_same=True,
                        ).to_dict()
                        if protocol in PROTOCOL_TARGET_INFO
                        else None
                    )
                    rows.append(
                        {
                            "dataset": "eegmmidb_full",
                            "backbone": backbone,
                            "alignment_arm": arm,
                            "operator": ARM_TO_OPERATOR[arm],
                            "outer_target": target,
                            "protocol": protocol,
                            "train_seed": TRAIN_SEED,
                            "scenario_seed": SCENARIO_SEED if protocol == PROTOCOL_D6 else None,
                            "device": "cpu",
                            "n_training_trials": (
                                provenance["n_training_trials"]
                                if backbone == "mdm_lwf_riemann"
                                else ts_bundle.n_training_trials
                            ),
                            "checkpoint_state_sha256": (
                                provenance["state_sha256"]
                                if backbone == "mdm_lwf_riemann"
                                else predictor.state_digest
                            ),
                            "train_seconds": train_seconds,
                            "predict_seconds": time.perf_counter() - predict_start,
                            "metrics": metrics,
                            "reference_mismatch_symbolic": symbolic,
                            "constant_prediction": detect_constant_prediction(
                                y_pred, y_true
                            ).to_dict(),
                        }
                    )
            print(f"  arm={arm:<12} target-{target:02d} done", flush=True)

    by_key: dict[tuple[str, str, str], dict[int, float]] = defaultdict(dict)
    for row in rows:
        by_key[(row["backbone"], row["protocol"], row["operator"])][row["outer_target"]] = row[
            "metrics"
        ]["balanced_accuracy"]

    tests: list[dict[str, Any]] = []
    for backbone in ("mdm_lwf_riemann", "tangentspace_logreg"):
        targets = sorted(by_key[(backbone, "P1_strict_past_ea", "ea_per_subject")])
        for name, left, right in PAIRS:
            a, b = by_key[(backbone, left[0], left[1])], by_key[(backbone, right[0], right[1])]
            tests.append(
                {
                    "backbone": backbone,
                    **stats.paired_test(name, [a[t] for t in targets], [b[t] for t in targets]),
                }
            )
    tests = stats.holm(tests)

    contingency = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for row in rows:
        if row["protocol"] not in MAIN_PROTOCOLS:
            continue
        triggered = bool(row["reference_mismatch_symbolic"]["triggered"])
        degenerate = bool(row["metrics"]["is_degenerate"])
        contingency[
            "tp"
            if triggered and degenerate
            else "fp"
            if triggered
            else "fn"
            if degenerate
            else "tn"
        ] += 1
    tp, fp, fn, tn = (contingency[k] for k in ("tp", "fp", "fn", "tn"))

    medians: list[dict[str, Any]] = []
    for backbone in ("mdm_lwf_riemann", "tangentspace_logreg"):
        for protocol in PROTOCOLS:
            entry: dict[str, Any] = {"backbone": backbone, "protocol": protocol}
            for operator in ("ea_pooled", "ea_per_subject", "no_alignment"):
                values = by_key[(backbone, protocol, operator)]
                degenerate = sum(
                    1
                    for r in rows
                    if r["backbone"] == backbone
                    and r["protocol"] == protocol
                    and r["operator"] == operator
                    and r["metrics"]["is_degenerate"]
                )
                entry[operator] = {
                    "median_balanced_accuracy": statistics.median(values.values()),
                    "n": len(values),
                    "n_degenerate": degenerate,
                }
            entry["ranking_best_first"] = sorted(
                ("ea_pooled", "ea_per_subject", "no_alignment"),
                key=lambda k: -entry[k]["median_balanced_accuracy"],
            )
            medians.append(entry)

    n = len(pool)
    payload = {
        "run": "EEGMMIDB full-cohort replication (N fixed, analysis plan unchanged)",
        "date": "2026-07-27",
        "dataset": "eegmmidb_full",
        "n_subjects": n,
        "subjects_renumbered": list(pool),
        "statistical_unit": f"independent outer-target subject (N={n})",
        "analysis_plan_unchanged": {
            "n_tests_in_holm_family": len(tests),
            "family_source_file": "scripts/detect_and_analyse_2026-07-27.py",
            "family_source_mtime": "2026-07-27 22:52:53",
            "family_frozen_before_results": True,
            "family_frozen_evidence": (
                "脚本 mtime 22:52:53 早于主网格产物 23:09:15 与检测器报告 23:27:02"
            ),
            "family_was_not_shrunk": True,
            "statistics": "paired Wilcoxon(exact, zero_method=wilcox) + rank-biserial "
            "+ bootstrap median CI(seed 20260727, 10000) + Holm",
            "thresholds_unchanged": frozen_thresholds(),
            "degenerate_criterion_unchanged": DEGENERATE_MIN_RECALL,
            "only_change": (
                f"N: 9 -> {n}（解除 train_source_model / train_tangent_space_model "
                "写死的 range(1, 10)）"
            ),
        },
        "power_note": {
            "min_possible_wilcoxon_p": 2.0 / (2.0**n),
            "min_possible_holm_p": min(1.0, len(tests) * 2.0 / (2.0**n)),
            "at_n9_min_possible_holm_p": min(1.0, len(tests) * 2.0 / (2.0**9)),
            "structural_barrier_removed": bool(len(tests) * 2.0 / (2.0**n) < 0.05),
        },
        "disclosure": (
            "N=9 的中间结果已被查看（artifacts/metrics/replication_eegmmidb_2026-07-27.json，"
            "保留不删）。扩到全队列的动机是发现协议在 N=9 下结构性无功效"
            "（Holm 下最小可能 p = 0.0546875 > 0.05），不是因为 9 个被试不显著。"
            "分析计划、检验族大小、统计量、阈值一字未改，只改 N。"
            "这是诚实扩充，不是 p-hacking —— 但不披露就是。"
        ),
        "supersedes_for_headline": "artifacts/metrics/replication_eegmmidb_2026-07-27.json (N=9)",
        "train_seed": TRAIN_SEED,
        "scenario_seed": SCENARIO_SEED,
        "device": "cpu",
        "peak_rss_bytes": int(process.memory_info().rss),
        "wall_seconds": time.perf_counter() - started,
        "reference_mismatch_contingency": {
            **contingency,
            "n": tp + fp + fn + tn,
            "sensitivity": (tp / (tp + fn)) if (tp + fn) else None,
            "specificity": (tn / (tn + fp)) if (tn + fp) else None,
        },
        "medians_and_ranking": medians,
        "paired_tests_holm_corrected": tests,
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")

    print(f"\n=== EEGMMIDB 全队列 N={n} ===")
    min_holm = payload["power_note"]["min_possible_holm_p"]
    print(f"  Holm 族大小 {len(tests)}；最小可能 Holm p = {min_holm!r}")
    print(f"  失配列联表 {payload['reference_mismatch_contingency']}")
    for entry in medians:
        if entry["protocol"] not in MAIN_PROTOCOLS:
            continue
        parts = " ".join(
            f"{k}={entry[k]['median_balanced_accuracy']:.4f}"
            f"(deg {entry[k]['n_degenerate']}/{entry[k]['n']})"
            for k in ("ea_pooled", "ea_per_subject", "no_alignment")
        )
        print(f"  {entry['backbone']:<22}{entry['protocol']:<24}{parts}")
        print(f"      ranking: {' > '.join(entry['ranking_best_first'])}")
    print("\n=== 14 个检验（Holm 校正后）===")
    for test in tests:
        flag = "SIG" if test["holm_significant_at_0.05"] else "ns "
        print(
            f"  [{flag}] {test['backbone']:<22}{test['comparison']:<52}"
            f"median Δ={test['median_delta']!r}  p={test['wilcoxon_p']!r}  "
            f"holm={test['holm_adjusted_p']!r}  rb={test['rank_biserial']!r}"
        )
    print(f"\n写入 {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
