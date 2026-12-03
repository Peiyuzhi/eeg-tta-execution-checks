"""Replay a fixed per-subject decoder with correct and injected pooled references.

The C-level, post-hoc protocol is frozen in experiments/EXP_ER_reference_repair_2026-09-06.
Run only through exp-runner adapter-local; historical grid/model code is read-only.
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

from mi_tta_audit.alignment import FrozenEuclideanAlignment, RunningEuclideanAlignment
from mi_tta_audit.backbone_ts import FrozenTangentSpacePredictor, train_tangent_space_model
from mi_tta_audit.hashing import array_digest, canonical_json_bytes, sha256_bytes
from mi_tta_audit.io import load_feature_stream, load_label_vault
from mi_tta_audit.model import FrozenMDMPredictor, load_source_model
from mi_tta_audit.stream import FeatureStream, PredictionRecord, ProtocolTiming, run_prediction_stream

EXPERIMENT = ROOT / "experiments" / "EXP_ER_reference_repair_2026-09-06"
PLAN_SHA = "cf9ccb823dea1a8946d1f0b83abfe6477692bb0f9ee7ecb0c18efbf134d41d99"
GRID_SHA = "d85f596e7bebc632e348666eeb13a2d58c854ab2f7d92d8026e9d3cab1d7b2e1"
MANIFEST_SHA = "4593076048f5b3f341e7364468d31a6a9c413aca43755ca39387a6ce2d59e58c"
INPUTS_SHA = "8937a5a31a4c6d5e045ab5b17cc26b3560619419908e4fe41f7a49062bf06e5e"
BACKBONES = ("mdm_lwf_riemann", "tangentspace_logreg")
BOOT_SEED = 20260906
BOOT_REPS = 10000


def sha(path: Path) -> str:
    """Return the SHA256 of materialized file bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReferenceReplayAdapter:
    """Maintain the same history in both arms, changing only transform selection."""

    def __init__(self, reference: np.ndarray, *, wrong: bool) -> None:
        self.running = RunningEuclideanAlignment(epsilon=1e-7, fallback_reference=reference)
        self.frozen = FrozenEuclideanAlignment(reference, epsilon=1e-7)
        self.reference = np.array(reference, dtype=np.float64, copy=True)
        self.wrong = wrong

    @property
    def observed_count(self) -> int:
        """Return the shared past-target observation count."""
        return self.running.observed_count

    @property
    def history_digest(self) -> str:
        """Hash history without the intervention label."""
        return self.running.state_digest()

    @property
    def applied_reference_digest(self) -> str:
        """Hash the reference that transform will actually use."""
        reference = None if self.wrong else self.running.reference_covariance
        return array_digest(self.reference if reference is None else reference)

    def reset(self, session: str) -> None:
        """Clear the same running history at each session boundary."""
        self.running.reset(session)
        self.frozen.reset(session)

    def observe(self, x: np.ndarray) -> None:
        """Observe only the raw trial, regardless of the selected transform."""
        self.running.observe(x)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Select the frozen or past-target whitener without modifying state."""
        return self.frozen.transform(x) if self.wrong else self.running.transform(x)

    def state_digest(self) -> str:
        """Cover both transform candidates and the intervention choice."""
        return sha256_bytes(canonical_json_bytes({
            "adapter": "ReferenceReplayAdapter:v1", "wrong": self.wrong,
            "running": self.running.state_digest(), "frozen": self.frozen.state_digest(),
        }))


def adjudicate(mdm_ci: list[float], ts_ci: list[float], *, valid: bool = True) -> str:
    """Apply the three frozen exits, including inclusive zero boundaries."""
    if not valid or not np.isfinite([*mdm_ci, *ts_ci]).all():
        return "INCONCLUSIVE"
    excludes = mdm_ci[0] > 0 or mdm_ci[1] < 0
    contains = ts_ci[0] <= 0 <= ts_ci[1]
    return "SUPPORTED" if excludes and contains else "REFUTED_NULL"


def summarize(correct: np.ndarray, wrong: np.ndarray, draws: np.ndarray) -> dict[str, Any]:
    """Summarize subject-paired differences using shared bootstrap draws."""
    diff = correct - wrong
    return {
        "median_correct": float(np.median(correct)),
        "median_wrong": float(np.median(wrong)),
        "median_paired_diff": float(np.median(diff)),
        "bootstrap_median_ci95": np.asarray(np.percentile(np.median(diff[draws], axis=1), [2.5, 97.5]), dtype=float).tolist(),
        "n_positive": int((diff > 0).sum()), "n_negative": int((diff < 0).sum()),
        "n_zero": int((diff == 0).sum()), "n_subjects": len(diff),
    }


def check_inputs() -> dict[str, Any]:
    """Reject any drift from the frozen protocol and input manifest."""
    if sha(EXPERIMENT / "PLAN.md") != PLAN_SHA or sha(EXPERIMENT / "inputs.json") != INPUTS_SHA:
        raise ValueError("frozen protocol/input manifest hash mismatch")
    state = json.loads((EXPERIMENT / "STATE.json").read_bytes())
    if state["plan_sha256"] != PLAN_SHA:
        raise ValueError("STATE protocol hash mismatch")
    for relative, entry in json.loads((EXPERIMENT / "inputs.json").read_bytes()).items():
        if sha(ROOT / relative) != entry["sha256"]:
            raise ValueError(f"input drift: {relative}")
    grid = STUDY / "artifacts/metrics/replication_eegmmidb_full_2026-07-27.json"
    manifest = STUDY / "data/manifests/dataset_summary_eegmmidb_full_2026-07-27.json"
    if sha(grid) != GRID_SHA or sha(manifest) != MANIFEST_SHA:
        raise ValueError("archived grid/dataset manifest hash mismatch")
    expected = {"numpy": "2.5.1", "scipy": "1.18.0", "pyriemann": "0.12",
                "scikit-learn": "1.9.0", "joblib": "1.5.3"}
    versions = {key: importlib.metadata.version(key) for key in expected}
    if versions != expected:
        raise ValueError(f"dependency drift: {versions}")
    return {"plan_sha256": PLAN_SHA, "inputs_sha256": INPUTS_SHA,
            "grid_sha256": GRID_SHA, "manifest_sha256": MANIFEST_SHA,
            "versions": versions, "python": sys.version, "platform": platform.platform()}


def traced_records(stream: FeatureStream, records: list[PredictionRecord],
                   reference: np.ndarray, wrong: bool) -> list[dict[str, Any]]:
    """Reconstruct and verify adapter states to attach actual-reference hashes."""
    trace = ReferenceReplayAdapter(reference, wrong=wrong)
    result = []
    for x, rec in zip(stream.x, records, strict=True):
        if rec.reset_before_prediction:
            trace.reset(rec.session)
        if trace.state_digest() != rec.adapter_digest_at_prediction:
            raise ValueError("reference trace disagrees with committed adapter state")
        item = {**rec.content_dict(), "applied_reference_sha256": trace.applied_reference_digest,
                "history_sha256": trace.history_digest}
        trace.observe(x)
        if trace.state_digest() != rec.adapter_digest_after_update:
            raise ValueError("reference trace disagrees after update")
        result.append(item)
    return result


def evaluate(y: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    """Evaluate committed predictions; target labels never enter the adapters."""
    recalls = [float((pred[y == c] == c).mean()) for c in np.unique(y)]
    exact = sum((Fraction(int((pred[y == c] == c).sum()), int((y == c).sum()))
                 for c in np.unique(y)), Fraction()) / len(np.unique(y))
    return {"balanced_accuracy": float(np.mean(recalls)), "recalls": recalls,
            "balanced_accuracy_fraction": [exact.numerator, exact.denominator],
            "is_degenerate": bool(len(np.unique(pred)) == 1 or min(recalls) < .10),
            "n_scored": len(y)}


def run(out: Path) -> dict[str, Any]:
    """Run the full 38-subject, two-backbone frozen replay."""
    started = time.perf_counter()
    provenance = check_inputs()
    code_paths = [Path(__file__), *sorted((STUDY / "src/mi_tta_audit").glob("*.py"))]
    code_hashes = {str(p.relative_to(ROOT)): sha(p) for p in code_paths}
    (out / "code_hashes.json").write_text(json.dumps(code_hashes, indent=2) + "\n")
    grid = json.loads((STUDY / "artifacts/metrics/replication_eegmmidb_full_2026-07-27.json").read_bytes())
    archived = {(r["outer_target"], r["backbone"], r["protocol"]): r for r in grid["rows"]
                if r["operator"] == "ea_per_subject"}
    features, labels = STUDY / "data/features_eegmmidb_full", STUDY / "data/labels_eegmmidb_full"
    pool = tuple(range(1, 39))
    per_subject = []
    n_model_anchors = n_ba_anchors = 0
    pred_dir = out / "predictions"
    pred_dir.mkdir()
    for target in pool:
        stream = load_feature_stream(features / f"sub-{target:02d}.npz")
        if stream.x.shape != (45, 22, 480):
            raise ValueError(f"unexpected feature shape for {target}: {stream.x.shape}")
        target_commits = []
        for backbone in BACKBONES:
            bundle = (load_source_model(STUDY / "artifacts/checkpoints" /
                                       f"eegfull_per-subject_target-{target:02d}.joblib")
                      if backbone == BACKBONES[0] else train_tangent_space_model(
                          features, labels, target, 20260716, "per-subject", subject_pool=pool))
            predictor = FrozenMDMPredictor(bundle) if backbone == BACKBONES[0] else FrozenTangentSpacePredictor(bundle)
            if tuple(bundle.source_subjects) != tuple(s for s in pool if s != target) or bundle.alignment != "per-subject":
                raise ValueError("training population or whitening mismatch")
            model_sha = predictor.state_digest
            if model_sha != archived[(target, backbone, "P1_strict_past_ea")]["checkpoint_state_sha256"]:
                raise ValueError(f"model anchor mismatch: {target} {backbone}")
            n_model_anchors += 1
            committed = {}
            for arm, wrong in (("correct", False), ("wrong", True)):
                recs = run_prediction_stream(stream, predictor, ReferenceReplayAdapter(
                    bundle.source_reference, wrong=wrong), ProtocolTiming.STRICT_PAST_ONLY)
                committed[arm] = traced_records(stream, recs, bundle.source_reference, wrong)
                # 标签加载前落盘不可变预测，不把评分掩码传给预测路径。
                path = pred_dir / f"sub-{target:02d}_{backbone}_{arm}.jsonl"
                with path.open("x") as fh:
                    for rec in committed[arm]:
                        fh.write(json.dumps(rec, sort_keys=True) + "\n")
                if predictor.state_digest != model_sha:
                    raise ValueError("decoder changed between interventions")
            for a, b in zip(committed["correct"], committed["wrong"], strict=True):
                for key in ("trial_id", "event_order", "observed_count_at_prediction",
                            "observed_count_after_update", "reset_before_prediction", "history_sha256"):
                    if a[key] != b[key]:
                        raise ValueError(f"intervention timing/history differs: {key}")
                if a["reset_before_prediction"] and a["probabilities"] != b["probabilities"]:
                    raise ValueError("cold-start predictions differ")
            target_commits.append((backbone, model_sha, committed))
        # 两骨干四条流均写完才打开当前目标标签。
        vault = load_label_vault(labels / f"sub-{target:02d}.npz")
        if tuple(vault.trial_ids) != stream.trial_ids:
            raise ValueError("label/feature trial IDs differ")
        mask = np.asarray(vault.score_eligible, dtype=bool)
        y = np.asarray(vault.labels)[mask]
        if mask.sum() != 45 or set(y) != {0, 1}:
            raise ValueError("score population differs from protocol")
        for backbone, model_sha, committed in target_commits:
            row = {"subject": target, "backbone": backbone, "model_sha256": model_sha}
            for arm, protocol in (("correct", "P1_strict_past_ea"), ("wrong", "P0_source")):
                pred = np.array([a["prediction"] for a in committed[arm]])[mask]
                row[arm] = evaluate(y, pred)
                if row[arm]["balanced_accuracy"] != archived[(target, backbone, protocol)]["metrics"]["balanced_accuracy"]:
                    raise ValueError(f"BA anchor mismatch: {target} {backbone} {arm}")
                n_ba_anchors += 1
            exact_diff = (Fraction(*row["correct"]["balanced_accuracy_fraction"])
                          - Fraction(*row["wrong"]["balanced_accuracy_fraction"]))
            row["paired_diff"] = float(exact_diff)
            row["paired_diff_fraction"] = [exact_diff.numerator, exact_diff.denominator]
            per_subject.append(row)
            print(f"committed subject={target:02d} backbone={backbone} model/BA/timing anchors OK", flush=True)
    draws = np.random.default_rng(BOOT_SEED).integers(0, 38, size=(BOOT_REPS, 38))
    primary, diffs = {}, {}
    for backbone in BACKBONES:
        rows = [r for r in per_subject if r["backbone"] == backbone]
        correct = np.array([Fraction(*r["correct"]["balanced_accuracy_fraction"]) for r in rows], dtype=object)
        wrong = np.array([Fraction(*r["wrong"]["balanced_accuracy_fraction"]) for r in rows], dtype=object)
        primary[backbone] = summarize(correct, wrong, draws)
        primary[backbone]["degenerate_correct"] = sum(r["correct"]["is_degenerate"] for r in rows)
        primary[backbone]["degenerate_wrong"] = sum(r["wrong"]["is_degenerate"] for r in rows)
        diffs[backbone] = correct - wrong
    interaction = summarize(diffs[BACKBONES[0]], diffs[BACKBONES[1]], draws)
    check_inputs()
    if any(sha(ROOT / relative) != h for relative, h in code_hashes.items()):
        raise ValueError("code drifted during run")
    return {"experiment": "E-R fixed-decoder reference repair", "level": "C / post hoc",
            "plan_sha256": PLAN_SHA, "provenance": provenance, "per_subject": per_subject,
            "primary": primary, "paired_interaction_mdm_minus_ts": interaction,
            "verdict": adjudicate(primary[BACKBONES[0]]["bootstrap_median_ci95"],
                                   primary[BACKBONES[1]]["bootstrap_median_ci95"]),
            "preflight": {"model_anchors_passed": n_model_anchors, "ba_anchors_passed": n_ba_anchors,
                          "input_files_passed_before_and_after": 114, "subjects": 38},
            "bootstrap": {"unit": "subject", "reps": BOOT_REPS, "seed": BOOT_SEED},
            "wall_seconds": time.perf_counter() - started}


def main() -> int:
    """Write adapter metrics, preserving failures as inconclusive attempts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.out.is_dir() or (args.out / "metrics.json").exists():
        parser.error("adapter must supply a new existing output directory")
    try:
        result = run(args.out)
        code = 0
    except (ValueError, RuntimeError, OSError) as exc:
        result = {"verdict": "INCONCLUSIVE", "reason": str(exc), "plan_sha256": PLAN_SHA}
        code = 3
    result["completed_at"] = datetime.now().astimezone().isoformat()
    (args.out / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k in {"verdict", "reason", "primary"}}, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
