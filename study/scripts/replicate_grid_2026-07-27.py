"""在**新数据集 / 新类别数**上复制 P0/P1/D1 × 3 算子 × 2 backbone 的失配实验。

## 设计冻结声明（在打开任何 outer 标签之前）

本脚本的判据与 BNCI 二分类主实验**完全相同**，且全部在 2026-07-27 事先写死：

- 三个算子 = `operators.OPERATORS`（ea_pooled / ea_per_subject / no_alignment）
- 失配判据 = `operators.matched_predict_reference` vs `operators.cli_predict_reference`
- 检测器阈值 = `detectors.frozen_thresholds()`
- 退化判据 = 单类预测 或 任一类 recall < 0.10
- 统计单位 = 独立 outer 被试

⇒ 复制实验没有任何一个自由度是看了结果之后选的。

用法::

    PYTHONPATH=src .venv/bin/python scripts/replicate_grid_2026-07-27.py bnci4c
    PYTHONPATH=src .venv/bin/python scripts/replicate_grid_2026-07-27.py eegmmidb
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score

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
from mi_tta_audit.hashing import array_digest
from mi_tta_audit.io import load_feature_stream, load_label_vault
from mi_tta_audit.model import FrozenMDMPredictor, train_source_model
from mi_tta_audit.operators import (
    ARM_TO_OPERATOR,
    PROTOCOL_TARGET_INFO,
    cli_predict_reference,
    matched_predict_reference,
)
from mi_tta_audit.stream import ProtocolTiming, run_prediction_stream

BASE = Path(__file__).resolve().parents[1]
TRAIN_SEED = 20260716
ARMS = ("global", "per-subject", "none")
PROTOCOLS = ("P0_source", "P1_strict_past_ea", "D1_current_sample_ea")
EPSILON = 1e-7
DEGENERATE_MIN_RECALL = 0.10


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    name: str
    features: Path
    labels: Path
    subjects: tuple[int, ...]
    n_classes: int
    note: str


SPECS = {
    "bnci4c": DatasetSpec(
        key="bnci4c",
        name="BNCI2014-001 four-class (left/right/feet/tongue)",
        features=BASE / "data/features_4class",
        labels=BASE / "data/labels_4class",
        subjects=tuple(range(1, 10)),
        n_classes=4,
        note="与二分类同源同预处理，仅放开类别过滤；零下载。",
    ),
    "eegmmidb": DatasetSpec(
        key="eegmmidb",
        name="EEGMMIDB / PhysioNet MMI left-vs-right fist imagery",
        features=BASE / "data/features_eegmmidb",
        labels=BASE / "data/labels_eegmmidb",
        subjects=(),  # 由 manifest 决定，运行时填
        n_classes=2,
        note="第二个 MI 数据集，本地缓存，零下载。",
    ),
}


def _subjects_from_disk(spec: DatasetSpec) -> tuple[int, ...]:
    if spec.subjects:
        return spec.subjects
    return tuple(sorted(int(p.stem.split("-")[1]) for p in spec.features.glob("sub-*.npz")))


def _train_mdm(spec: DatasetSpec, target: int, arm: str, subjects: tuple[int, ...]) -> Path:
    output = BASE / f"artifacts/checkpoints/repl_{spec.key}_{arm}_target-{target:02d}.joblib"
    train_source_model(
        feature_dir=spec.features,
        label_dir=spec.labels,
        target_subject=target,
        seed=TRAIN_SEED,
        output=output,
        source_subjects=tuple(s for s in subjects if s != target),
        alignment=arm,
    )
    return output


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict[str, Any]:
    labels = list(range(n_classes))
    per_class = recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    return {
        "n_scored": int(y_true.size),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred, labels=labels)),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
        ),
        "recall_per_class": [float(v) for v in per_class],
        "distinct_predictions": sorted(set(int(v) for v in y_pred.tolist())),
        "is_degenerate": bool(
            len(set(y_pred.tolist())) < 2 or float(per_class.min()) < DEGENERATE_MIN_RECALL
        ),
    }


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0] not in SPECS:
        print(f"用法: replicate_grid_2026-07-27.py {{{'|'.join(SPECS)}}}")
        return 2
    spec = SPECS[argv[0]]
    if not spec.features.is_dir():
        print(f"NOT_AVAILABLE: {spec.features} 不存在 ⇒ 先跑对应的 prepare 脚本")
        return 1
    subjects = _subjects_from_disk(spec)
    if len(subjects) < 3:
        print(f"NOT_AVAILABLE: 只找到 {len(subjects)} 个被试，无法做 LOSO")
        return 1

    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for arm in ARMS:
        for target in subjects:
            checkpoint = _train_mdm(spec, target, arm, subjects)
            from mi_tta_audit.model import load_source_model

            bundle = load_source_model(checkpoint)
            ts_bundle = (
                train_tangent_space_model(spec.features, spec.labels, target, TRAIN_SEED, arm)
                if len(subjects) == 9
                else None
            )
            stream = load_feature_stream(spec.features / f"sub-{target:02d}.npz")
            vault = load_label_vault(spec.labels / f"sub-{target:02d}.npz")
            mask = np.asarray(vault.score_eligible, dtype=bool)
            y_true = np.asarray(vault.labels, dtype=int)[mask]

            backbones: list[tuple[str, Any, np.ndarray]] = [
                ("mdm_lwf_riemann", FrozenMDMPredictor(bundle), bundle.source_reference)
            ]
            if ts_bundle is not None:
                backbones.append(
                    (
                        "tangentspace_logreg",
                        FrozenTangentSpacePredictor(ts_bundle),
                        ts_bundle.source_reference,
                    )
                )
            for backbone, predictor, reference in backbones:
                for protocol in PROTOCOLS:
                    timing = ProtocolTiming(protocol)
                    adapter = predict_adapter(timing, reference, EPSILON)
                    records = run_prediction_stream(stream, predictor, adapter, timing)
                    by_id = {r.trial_id: r.prediction for r in records}
                    y_pred = np.asarray([by_id[t] for t in vault.trial_ids], dtype=int)[mask]
                    metrics = _metrics(y_true, y_pred, spec.n_classes)
                    symbolic = detect_reference_mismatch(
                        train_arm=arm,
                        train_reference_digest=matched_predict_reference(
                            ARM_TO_OPERATOR[arm], PROTOCOL_TARGET_INFO[protocol]
                        ),
                        predict_reference_digest=cli_predict_reference(protocol),
                        expected_same=True,
                    )
                    constant = detect_constant_prediction(y_pred, y_true)
                    rows.append(
                        {
                            "dataset": spec.key,
                            "backbone": backbone,
                            "alignment_arm": arm,
                            "operator": ARM_TO_OPERATOR[arm],
                            "outer_target": target,
                            "protocol": protocol,
                            "train_seed": TRAIN_SEED,
                            "device": "cpu",
                            "predict_reference_digest": array_digest(reference),
                            "metrics": metrics,
                            "reference_mismatch_symbolic": symbolic.to_dict(),
                            "constant_prediction": constant.to_dict(),
                        }
                    )
            print(f"  {spec.key} arm={arm:<12} target-{target:02d} done", flush=True)

    contingency = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for row in rows:
        triggered = bool(row["reference_mismatch_symbolic"]["triggered"])
        degenerate = bool(row["metrics"]["is_degenerate"])
        key = (
            "tp"
            if triggered and degenerate
            else "fp"
            if triggered
            else "fn"
            if degenerate
            else "tn"
        )
        contingency[key] += 1
    tp, fp, fn, tn = (contingency[k] for k in ("tp", "fp", "fn", "tn"))

    medians: list[dict[str, Any]] = []
    for backbone in sorted({r["backbone"] for r in rows}):
        for protocol in PROTOCOLS:
            entry: dict[str, Any] = {"backbone": backbone, "protocol": protocol}
            for operator in ("ea_pooled", "ea_per_subject", "no_alignment"):
                values = [
                    r["metrics"]["balanced_accuracy"]
                    for r in rows
                    if r["backbone"] == backbone
                    and r["protocol"] == protocol
                    and r["operator"] == operator
                ]
                degenerate = sum(
                    1
                    for r in rows
                    if r["backbone"] == backbone
                    and r["protocol"] == protocol
                    and r["operator"] == operator
                    and r["metrics"]["is_degenerate"]
                )
                if values:
                    entry[operator] = {
                        "median_balanced_accuracy": statistics.median(values),
                        "n": len(values),
                        "n_degenerate": degenerate,
                    }
            present = [k for k in ("ea_pooled", "ea_per_subject", "no_alignment") if k in entry]
            entry["ranking_best_first"] = sorted(
                present, key=lambda k: -entry[k]["median_balanced_accuracy"]
            )
            medians.append(entry)

    payload = {
        "run": f"replication grid on {spec.name}",
        "date": "2026-07-27",
        "dataset": spec.key,
        "dataset_name": spec.name,
        "dataset_note": spec.note,
        "n_classes": spec.n_classes,
        "subjects": list(subjects),
        "n_subjects": len(subjects),
        "design_frozen_before_outer_labels": True,
        "frozen_thresholds": frozen_thresholds(),
        "chance_level_balanced_accuracy": 1.0 / spec.n_classes,
        "constant_output_fingerprint_macro_f1": 1.0 / spec.n_classes,
        "reference_mismatch_contingency": {
            **contingency,
            "n": tp + fp + fn + tn,
            "sensitivity": (tp / (tp + fn)) if (tp + fn) else None,
            "specificity": (tn / (tn + fp)) if (tn + fp) else None,
        },
        "medians_and_ranking": medians,
        "wall_seconds": time.perf_counter() - started,
        "rows": rows,
    }
    out = BASE / f"artifacts/metrics/replication_{spec.key}_2026-07-27.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")

    print(f"\n=== {spec.name} ===")
    print(f"  失配检测器列联表: {payload['reference_mismatch_contingency']}")
    for entry in medians:
        parts = " ".join(
            f"{k}={entry[k]['median_balanced_accuracy']:.4f}"
            f"(deg {entry[k]['n_degenerate']}/{entry[k]['n']})"
            for k in ("ea_pooled", "ea_per_subject", "no_alignment")
            if k in entry
        )
        print(f"  {entry['backbone']:<22}{entry['protocol']:<24}{parts}")
        print(f"      ranking: {' > '.join(entry['ranking_best_first'])}")
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
