"""Inject three protocol faults at the real prediction entry point and read the checks.

The protocol is frozen in experiments/EXP_E1_fault_injection_2026-09-07 (PLAN sha
3b36616b70ec...). Run only through exp-runner adapter-local; the historical grid,
model code and the six frozen detector constants are read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "04_跨被试运动想象_TTA_免校准" / "03_数据与基线"
sys.path.insert(0, str(STUDY / "src"))

import mi_tta_audit.detectors as det
from mi_tta_audit.alignment import FrozenEuclideanAlignment, RunningEuclideanAlignment
from mi_tta_audit.backbone_ts import (
    FrozenTangentSpacePredictor,
    train_tangent_space_model,
)
from mi_tta_audit.hashing import array_digest, canonical_json_bytes, sha256_bytes
from mi_tta_audit.io import load_feature_stream, load_label_vault
from mi_tta_audit.model import FrozenMDMPredictor, load_source_model
from mi_tta_audit.operators import TARGET_INFO_PAST_ONLY, matched_predict_reference
from mi_tta_audit.stream import (
    FeatureStream,
    PredictionRecord,
    ProtocolTiming,
    run_prediction_stream,
)

EXPERIMENT = ROOT / "experiments" / "EXP_E1_fault_injection_2026-09-07"
PLAN_SHA = "3b36616b70ec989957148c17ea0d4b48630e2f6ea83c49b7c9dbf5050e567f51"
GRID_SHA = "d85f596e7bebc632e348666eeb13a2d58c854ab2f7d92d8026e9d3cab1d7b2e1"
MANIFEST_SHA = "4593076048f5b3f341e7364468d31a6a9c413aca43755ca39387a6ce2d59e58c"
INPUTS_SHA = "8937a5a31a4c6d5e045ab5b17cc26b3560619419908e4fe41f7a49062bf06e5e"
BACKBONES = ("mdm_lwf_riemann", "tangentspace_logreg")
EPSILON = 1e-7

#: 四分支 -> (协议, 是否用 pooled 替换 transform, 是否漏 reset, 归档锚点协议)。
ARMS: tuple[tuple[str, ProtocolTiming, bool, bool, str | None], ...] = (
    ("normal", ProtocolTiming.STRICT_PAST_ONLY, False, False, "P1_strict_past_ea"),
    ("f1_pooled_reference", ProtocolTiming.STRICT_PAST_ONLY, True, False, "P0_source"),
    ("f2_missed_reset", ProtocolTiming.STRICT_PAST_ONLY, False, True, None),
    (
        "f3_wrong_update_order",
        ProtocolTiming.CURRENT_SAMPLE_TRANSDUCTIVE,
        False,
        False,
        "D1_current_sample_ea",
    ),
)
#: PLAN「Endpoints 第 3 条」冻结的 (R1,R2,R3) 触发签名，结果偏离照报不改。
SIGNATURES: dict[str, tuple[bool, bool, bool]] = {
    "normal": (False, False, False),
    "f1_pooled_reference": (True, False, False),
    "f2_missed_reset": (False, True, False),
    "f3_wrong_update_order": (False, True, True),
}
DESIGNATED = {
    "f1_pooled_reference": "R1",
    "f2_missed_reset": "R2",
    "f3_wrong_update_order": "R3",
}
#: 判据代号 -> 逐 run 读出字典里的键名。
CHECK_FIELDS = {
    "R1": "R1_reference_contract",
    "R2": "R2_reset_contract",
    "R3": "R3_order_contract",
}


def sha(path: Path) -> str:
    """Return the SHA256 of materialized file bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FaultAdapter:
    """Real-entry-point adapter carrying one optional injected protocol fault."""

    def __init__(
        self, reference: np.ndarray, *, pooled_substitution: bool, skip_reset: bool
    ) -> None:
        self.running = RunningEuclideanAlignment(
            epsilon=EPSILON, fallback_reference=reference
        )
        self.frozen = FrozenEuclideanAlignment(reference, epsilon=EPSILON)
        self.reference = np.array(reference, dtype=np.float64, copy=True)
        self.pooled_substitution = pooled_substitution
        self.skip_reset = skip_reset

    @property
    def observed_count(self) -> int:
        """Return the past-target observation count the runner will commit."""
        return self.running.observed_count

    @property
    def history_digest(self) -> str:
        """Hash history without the intervention label."""
        return self.running.state_digest()

    @property
    def applied_reference_digest(self) -> str:
        """Hash the reference the next transform will actually apply."""
        reference = (
            None if self.pooled_substitution else self.running.reference_covariance
        )
        return array_digest(self.reference if reference is None else reference)

    def reset(self, session: str) -> None:
        """Clear running history unless the missed-reset fault is injected."""
        if self.skip_reset:
            return
        self.running.reset(session)
        self.frozen.reset(session)

    def observe(self, x: np.ndarray) -> None:
        """Observe the raw trial regardless of which transform is selected."""
        self.running.observe(x)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Apply the frozen pooled or the past-target whitener without mutating state."""
        return (
            self.frozen.transform(x)
            if self.pooled_substitution
            else self.running.transform(x)
        )

    def state_digest(self) -> str:
        """Cover both transform candidates and both injected-fault switches."""
        return sha256_bytes(
            canonical_json_bytes(
                {
                    "adapter": "FaultAdapter:v1",
                    "pooled_substitution": self.pooled_substitution,
                    "skip_reset": self.skip_reset,
                    "running": self.running.state_digest(),
                    "frozen": self.frozen.state_digest(),
                }
            )
        )


def traced_records(
    stream: FeatureStream,
    records: list[PredictionRecord],
    reference: np.ndarray,
    *,
    pooled_substitution: bool,
    skip_reset: bool,
) -> list[dict[str, Any]]:
    """Replay adapter state alongside the committed records to attach applied-reference hashes."""
    trace = FaultAdapter(
        reference, pooled_substitution=pooled_substitution, skip_reset=skip_reset
    )
    result = []
    for x, rec in zip(stream.x, records, strict=True):
        if rec.reset_before_prediction:
            trace.reset(rec.session)
        if rec.protocol == ProtocolTiming.CURRENT_SAMPLE_TRANSDUCTIVE.value:
            trace.observe(x)
        if trace.state_digest() != rec.adapter_digest_at_prediction:
            raise ValueError("reference trace disagrees with committed adapter state")
        item = {
            **rec.content_dict(),
            "applied_reference_sha256": trace.applied_reference_digest,
            "history_sha256": trace.history_digest,
        }
        if rec.protocol != ProtocolTiming.CURRENT_SAMPLE_TRANSDUCTIVE.value:
            trace.observe(x)
        if trace.state_digest() != rec.adapter_digest_after_update:
            raise ValueError("reference trace disagrees after update")
        result.append(item)
    return result


def read_checks(committed: list[dict[str, Any]], pooled_digest: str) -> dict[str, Any]:
    """Apply the four frozen readout rules to committed execution records only."""
    # R1：只看非冷启动 trial 的实际 applied reference，合同要求它不得等于 pooled。
    post_cold = [r for r in committed if r["observed_count_at_prediction"] >= 1]
    r1_hits = [
        r["trial_id"]
        for r in post_cold
        if r["applied_reference_sha256"] == pooled_digest
    ]
    r1 = det.detect_reference_mismatch(
        train_arm="per-subject EA (fixed decoder)",
        train_reference_digest=pooled_digest,
        predict_reference_digest=pooled_digest
        if r1_hits
        else "<no post-cold-start trial applied the pooled reference>",
        expected_same=False,
    )
    # R2：会话边界上运行器实测到的 observed_count，逐字送进冻结判据。
    counts = [
        r["observed_count_at_prediction"]
        for r in committed
        if r["reset_before_prediction"]
    ]
    r2 = det.detect_reset_violation(counts)
    # R3：录下来的 event_order 里 observe 是否排在 predict_recorded 之前。
    r3_hits = [
        r["trial_id"]
        for r in committed
        if "observe" in r["event_order"]
        and r["event_order"].index("observe")
        < r["event_order"].index("predict_recorded")
    ]
    r4 = det.detect_constant_prediction([r["prediction"] for r in committed])
    return {
        "R1_reference_contract": {
            "triggered": bool(r1.triggered),
            "n_post_cold_start": len(post_cold),
            "n_trials_applying_pooled": len(r1_hits),
        },
        "R2_reset_contract": {
            "triggered": bool(r2.triggered),
            "observed_counts_at_session_start": counts,
            "n_sessions": len(counts),
        },
        "R3_order_contract": {
            "triggered": bool(r3_hits),
            "n_trials_observe_before_predict": len(r3_hits),
            "n_trials": len(committed),
        },
        "R4_output_health": {
            "triggered": bool(r4.triggered),
            "modal_fraction": float(r4.statistic),
            "n_distinct_predicted_classes": r4.detail["n_distinct_classes"],
        },
        "pattern": [bool(r1.triggered), bool(r2.triggered), bool(r3_hits)],
    }


def check_inputs() -> dict[str, Any]:
    """Reject any drift from the frozen protocol and input manifest."""
    if (
        sha(EXPERIMENT / ("PLAN" + ".md")) != PLAN_SHA
        or sha(EXPERIMENT / "inputs.json") != INPUTS_SHA
    ):
        raise ValueError("frozen protocol/input manifest hash mismatch")
    state = json.loads((EXPERIMENT / "STATE.json").read_bytes())
    if state["plan_sha256"] != PLAN_SHA:
        raise ValueError("STATE protocol hash mismatch")
    for relative, entry in json.loads(
        (EXPERIMENT / "inputs.json").read_bytes()
    ).items():
        if sha(ROOT / relative) != entry["sha256"]:
            raise ValueError(f"input drift: {relative}")
    grid = STUDY / "artifacts/metrics/replication_eegmmidb_full_2026-07-27.json"
    manifest = STUDY / "data/manifests/dataset_summary_eegmmidb_full_2026-07-27.json"
    if sha(grid) != GRID_SHA or sha(manifest) != MANIFEST_SHA:
        raise ValueError("archived grid/dataset manifest hash mismatch")
    expected = {
        "numpy": "2.5.1",
        "scipy": "1.18.0",
        "pyriemann": "0.12",
        "scikit-learn": "1.9.0",
        "joblib": "1.5.3",
    }
    versions = {key: importlib.metadata.version(key) for key in expected}
    if versions != expected:
        raise ValueError(f"dependency drift: {versions}")
    return {
        "plan_sha256": PLAN_SHA,
        "inputs_sha256": INPUTS_SHA,
        "grid_sha256": GRID_SHA,
        "manifest_sha256": MANIFEST_SHA,
        "versions": versions,
        "python": sys.version,
        "platform": platform.platform(),
    }


def evaluate(y: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    """Evaluate committed predictions; target labels never enter the adapters."""
    classes = np.unique(y)
    recalls = [float((pred[y == c] == c).mean()) for c in classes]
    exact = sum(
        (
            Fraction(int((pred[y == c] == c).sum()), int((y == c).sum()))
            for c in classes
        ),
        Fraction(),
    ) / len(classes)
    return {
        "balanced_accuracy": float(np.mean(recalls)),
        "balanced_accuracy_fraction": [exact.numerator, exact.denominator],
        "is_degenerate": bool(len(np.unique(pred)) == 1 or min(recalls) < 0.10),
        "n_scored": len(y),
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Fold per-run readouts into the four frozen endpoints."""
    out: dict[str, Any] = {}
    normals = [r for r in rows if r["arm"] == "normal"]
    out["false_alarm"] = {
        "n_normal_runs": len(normals),
        "n_any_of_R1_R2_R3_fired": sum(any(r["checks"]["pattern"]) for r in normals),
        "n_R4_fired": sum(
            r["checks"]["R4_output_health"]["triggered"] for r in normals
        ),
    }
    for arm, _protocol, _sub, _skip, _anchor in ARMS:
        if arm == "normal":
            continue
        runs = [r for r in rows if r["arm"] == arm]
        key = DESIGNATED[arm]
        field = CHECK_FIELDS[key]
        designated = [r for r in runs if r["checks"][field]["triggered"]]
        signature = SIGNATURES[arm]
        per_backbone = {}
        for backbone in BACKBONES:
            sub = [r for r in runs if r["backbone"] == backbone]
            fired = [r for r in sub if r["checks"][field]["triggered"]]
            per_backbone[backbone] = {
                "n_runs": len(sub),
                "n_detected_by_designated_check": len(fired),
                "n_output_health_silent_while_detected": sum(
                    not r["checks"]["R4_output_health"]["triggered"] for r in fired
                ),
                "n_degenerate": sum(r["is_degenerate"] for r in sub),
                "median_balanced_accuracy": float(
                    np.median([r["balanced_accuracy"] for r in sub])
                ),
            }
        out[arm] = {
            "designated_check": key,
            "n_runs": len(runs),
            "n_detected_by_designated_check": len(designated),
            "n_matching_declared_signature": sum(
                tuple(r["checks"]["pattern"]) == signature for r in runs
            ),
            "declared_signature": list(signature),
            "observed_patterns": sorted(
                {str(tuple(r["checks"]["pattern"])) for r in runs}
            ),
            "n_output_health_silent_while_detected": sum(
                not r["checks"]["R4_output_health"]["triggered"] for r in designated
            ),
            "per_backbone": per_backbone,
        }
    return out


def adjudicate(summary: dict[str, Any], anchors_ok: bool) -> str:
    """Apply the three frozen exits."""
    if not anchors_ok:
        return "INCONCLUSIVE"
    if summary["false_alarm"]["n_any_of_R1_R2_R3_fired"] != 0:
        return "PARTIAL"
    for arm in DESIGNATED:
        block = summary[arm]
        if block["n_detected_by_designated_check"] != block["n_runs"]:
            return "PARTIAL"
        if block["n_matching_declared_signature"] != block["n_runs"]:
            return "PARTIAL"
    return "SUPPORTED"


def run(out: Path, subjects: tuple[int, ...]) -> dict[str, Any]:
    """Run the frozen four-branch injection over the requested subjects."""
    started = time.perf_counter()
    provenance = check_inputs()
    code_paths = [Path(__file__), *sorted((STUDY / "src/mi_tta_audit").glob("*.py"))]
    code_hashes = {str(p.relative_to(ROOT)): sha(p) for p in code_paths}
    (out / "code_hashes.json").write_text(json.dumps(code_hashes, indent=2) + "\n")
    grid = json.loads(
        (
            STUDY / "artifacts/metrics/replication_eegmmidb_full_2026-07-27.json"
        ).read_bytes()
    )
    archived = {
        (r["outer_target"], r["backbone"], r["protocol"]): r
        for r in grid["rows"]
        if r["operator"] == "ea_per_subject"
    }
    features, labels = (
        STUDY / "data/features_eegmmidb_full",
        STUDY / "data/labels_eegmmidb_full",
    )
    pool = tuple(range(1, 39))
    contract = matched_predict_reference("ea_per_subject", TARGET_INFO_PAST_ONLY)
    if contract != "target_running":
        raise ValueError(f"unexpected contract for the per-subject arm: {contract}")
    pred_dir = out / "predictions"
    pred_dir.mkdir()
    rows: list[dict[str, Any]] = []
    n_model_anchors = n_ba_anchors = n_paired_trials = 0
    for target in subjects:
        stream = load_feature_stream(features / f"sub-{target:02d}.npz")
        if stream.x.shape != (45, 22, 480):
            raise ValueError(f"unexpected feature shape for {target}: {stream.x.shape}")
        target_commits = []
        for backbone in BACKBONES:
            bundle = (
                load_source_model(
                    STUDY
                    / "artifacts/checkpoints"
                    / f"eegfull_per-subject_target-{target:02d}.joblib"
                )
                if backbone == BACKBONES[0]
                else train_tangent_space_model(
                    features, labels, target, 20260716, "per-subject", subject_pool=pool
                )
            )
            predictor = (
                FrozenMDMPredictor(bundle)
                if backbone == BACKBONES[0]
                else FrozenTangentSpacePredictor(bundle)
            )
            if (
                tuple(bundle.source_subjects) != tuple(s for s in pool if s != target)
                or bundle.alignment != "per-subject"
            ):
                raise ValueError("training population or whitening mismatch")
            model_sha = predictor.state_digest
            if (
                model_sha
                != archived[(target, backbone, "P1_strict_past_ea")][
                    "checkpoint_state_sha256"
                ]
            ):
                raise ValueError(f"model anchor mismatch: {target} {backbone}")
            n_model_anchors += 1
            pooled_digest = array_digest(
                np.asarray(bundle.source_reference, dtype=np.float64)
            )
            committed: dict[str, list[dict[str, Any]]] = {}
            for arm, protocol, substitution, skip_reset, _anchor in ARMS:
                recs = run_prediction_stream(
                    stream,
                    predictor,
                    FaultAdapter(
                        bundle.source_reference,
                        pooled_substitution=substitution,
                        skip_reset=skip_reset,
                    ),
                    protocol,
                )
                committed[arm] = traced_records(
                    stream,
                    recs,
                    bundle.source_reference,
                    pooled_substitution=substitution,
                    skip_reset=skip_reset,
                )
                # 标签加载前落盘不可变预测，不把评分掩码传给预测路径。
                path = pred_dir / f"sub-{target:02d}_{backbone}_{arm}.jsonl"
                with path.open("x") as fh:
                    for rec in committed[arm]:
                        fh.write(json.dumps(rec, sort_keys=True) + "\n")
                if predictor.state_digest != model_sha:
                    raise ValueError("decoder changed between interventions")
            for a, b in zip(
                committed["normal"], committed["f1_pooled_reference"], strict=True
            ):
                for key in (
                    "trial_id",
                    "event_order",
                    "observed_count_at_prediction",
                    "observed_count_after_update",
                    "reset_before_prediction",
                    "history_sha256",
                ):
                    if a[key] != b[key]:
                        raise ValueError(
                            f"F1 timing/history differs from its control: {key}"
                        )
                n_paired_trials += 1
            target_commits.append((backbone, model_sha, pooled_digest, committed))
        # 八条流全部落盘后才打开当前目标的标签金库。
        vault = load_label_vault(labels / f"sub-{target:02d}.npz")
        if tuple(vault.trial_ids) != stream.trial_ids:
            raise ValueError("label/feature trial IDs differ")
        mask = np.asarray(vault.score_eligible, dtype=bool)
        y = np.asarray(vault.labels)[mask]
        if mask.sum() != 45 or set(y) != {0, 1}:
            raise ValueError("score population differs from protocol")
        for backbone, model_sha, pooled_digest, commits in target_commits:
            for arm, _protocol, _sub, _skip, anchor in ARMS:
                records = commits[arm]
                pred = np.array([r["prediction"] for r in records])[mask]
                scores = evaluate(y, pred)
                if anchor is not None:
                    if (
                        scores["balanced_accuracy"]
                        != archived[(target, backbone, anchor)]["metrics"][
                            "balanced_accuracy"
                        ]
                    ):
                        raise ValueError(
                            f"BA anchor mismatch: {target} {backbone} {arm}"
                        )
                    n_ba_anchors += 1
                rows.append(
                    {
                        "subject": target,
                        "backbone": backbone,
                        "arm": arm,
                        "model_sha256": model_sha,
                        "anchor_protocol": anchor,
                        "checks": read_checks(records, pooled_digest),
                        **scores,
                    }
                )
        print(
            f"committed subject={target:02d} four arms x two backbones; anchors OK",
            flush=True,
        )
    summary = aggregate(rows)
    check_inputs()
    if any(sha(ROOT / relative) != h for relative, h in code_hashes.items()):
        raise ValueError("code drifted during run")
    expected_ba_anchors = (
        len(subjects) * len(BACKBONES) * sum(1 for a in ARMS if a[4] is not None)
    )
    anchors_ok = (
        n_model_anchors == len(subjects) * len(BACKBONES)
        and n_ba_anchors == expected_ba_anchors
    )
    return {
        "experiment": "E1 real-entry-point fault injection",
        "level": "C / post hoc",
        "plan_sha256": PLAN_SHA,
        "provenance": provenance,
        "contract": contract,
        "arms": [a[0] for a in ARMS],
        "per_run": rows,
        "summary": summary,
        "verdict": adjudicate(summary, anchors_ok),
        "preflight": {
            "model_anchors_passed": n_model_anchors,
            "ba_anchors_passed": n_ba_anchors,
            "ba_anchors_expected": expected_ba_anchors,
            "f1_control_paired_trials_identical": n_paired_trials,
            "input_files_passed_before_and_after": 114,
            "subjects": len(subjects),
        },
        "wall_seconds": time.perf_counter() - started,
    }


def main() -> int:
    """Write adapter metrics, preserving failures as inconclusive attempts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 39)))
    args = parser.parse_args()
    if not args.out.is_dir() or (args.out / "metrics.json").exists():
        parser.error("adapter must supply a new existing output directory")
    try:
        result = run(args.out, tuple(args.subjects))
        code = 0
    except (ValueError, RuntimeError, OSError) as exc:
        result = {
            "verdict": "INCONCLUSIVE",
            "reason": str(exc),
            "plan_sha256": PLAN_SHA,
        }
        code = 3
    result["completed_at"] = datetime.now().astimezone().isoformat()
    (args.out / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k in {"verdict", "reason", "summary", "preflight"}
            },
            indent=2,
        )
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
