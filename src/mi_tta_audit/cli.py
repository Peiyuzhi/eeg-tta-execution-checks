"""Auditable CLI with a physically label-free prediction command."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from mi_tta_audit.alignment import FrozenEuclideanAlignment, RunningEuclideanAlignment
from mi_tta_audit.data import SUBJECTS, prepare_dataset
from mi_tta_audit.folds import build_nested_loso_manifest
from mi_tta_audit.hashing import sha256_file
from mi_tta_audit.io import (
    load_feature_stream,
    load_label_vault,
    load_prediction_records,
    write_json,
    write_jsonl,
)
from mi_tta_audit.metrics import LabelVault, evaluate_predictions
from mi_tta_audit.model import (
    ALIGNMENTS,
    FrozenMDMPredictor,
    load_source_model,
    model_state_digest,
    train_source_model,
)
from mi_tta_audit.provenance import capture_environment
from mi_tta_audit.stream import (
    PredictionRecord,
    ProtocolTiming,
    prediction_content_digest,
    run_prediction_stream,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser; predict intentionally has no labels option."""
    parser = argparse.ArgumentParser(prog="mi-tta-audit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    environment = subparsers.add_parser("environment", help="capture exact environment")
    environment.add_argument("--output", required=True)

    prepare = subparsers.add_parser("prepare", help="download and materialize ordered data")
    prepare.add_argument("--raw-dir", required=True)
    prepare.add_argument("--features-dir", required=True)
    prepare.add_argument("--labels-dir", required=True)
    prepare.add_argument("--manifest-dir", required=True)
    prepare.add_argument("--subjects", nargs="+", type=int, default=list(SUBJECTS))

    folds = subparsers.add_parser("folds", help="write all nested LOSO manifests")
    folds.add_argument("--output-dir", required=True)

    train = subparsers.add_parser("train", help="fit a target-excluded source checkpoint")
    train.add_argument("--features-dir", required=True)
    train.add_argument("--labels-dir", required=True)
    train.add_argument("--target-subject", required=True, type=int)
    train.add_argument("--seed", required=True, type=int)
    train.add_argument("--output", required=True)
    # 2026-07-26（T22）新增两个**可选**开关；都不传时行为与已存档产物逐位一致。
    train.add_argument("--source-subjects", nargs="+", type=int, default=None)
    train.add_argument("--alignment", choices=list(ALIGNMENTS), default="global")
    # 空模型臂专用（T23 臂 2）。打上就不是真实结果，provenance 里会记下来。
    train.add_argument("--shuffle-source-labels", action="store_true")

    predict = subparsers.add_parser("predict", help="run a label-free target stream")
    predict.add_argument("--features", required=True)
    predict.add_argument("--model", required=True)
    predict.add_argument(
        "--protocol",
        required=True,
        choices=[protocol.value for protocol in ProtocolTiming],
    )
    predict.add_argument("--output", required=True)

    evaluate = subparsers.add_parser("evaluate", help="join committed predictions to labels")
    evaluate.add_argument("--predictions", required=True)
    evaluate.add_argument("--labels", required=True)
    evaluate.add_argument("--output", required=True)
    return parser


def _display(value: dict[str, object]) -> None:
    print(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _run_prepare(args: argparse.Namespace) -> dict[str, object]:
    def progress(subject: int) -> None:
        print(f"prepared subject {subject}/9", flush=True)

    return prepare_dataset(
        subjects=args.subjects,
        raw_dir=Path(args.raw_dir),
        feature_dir=Path(args.features_dir),
        label_dir=Path(args.labels_dir),
        manifest_dir=Path(args.manifest_dir),
        progress=progress,
    )


def _run_folds(args: argparse.Namespace) -> dict[str, object]:
    output_dir = Path(args.output_dir)
    for target in SUBJECTS:
        write_json(
            output_dir / f"outer_target-{target:02d}.json",
            build_nested_loso_manifest(SUBJECTS, target),
        )
    return {"status": "completed", "n_outer_folds": len(SUBJECTS)}


def _run_predict(args: argparse.Namespace) -> dict[str, object]:
    feature_path = Path(args.features)
    model_path = Path(args.model)
    output_path = Path(args.output)
    stream = load_feature_stream(feature_path)
    bundle = load_source_model(model_path)
    if stream.subject != bundle.outer_target:
        raise ValueError("feature subject does not match checkpoint outer target")

    protocol = ProtocolTiming(args.protocol)
    if protocol is ProtocolTiming.SOURCE_ONLY:
        adapter = FrozenEuclideanAlignment(bundle.source_reference, epsilon=bundle.epsilon)
    else:
        adapter = RunningEuclideanAlignment(
            epsilon=bundle.epsilon, fallback_reference=bundle.source_reference
        )
    predictor = FrozenMDMPredictor(bundle)
    records = run_prediction_stream(stream, predictor, adapter, protocol)
    write_jsonl(output_path, [record.content_dict() for record in records])
    metadata = {
        "status": "completed",
        "protocol": protocol.value,
        "target_subject": stream.subject,
        "n_predictions": len(records),
        "zero_warmup": True,
        "prediction_batch_size": 1,
        "shuffle": False,
        "session_reset": True,
        "labels_opened_by_predict_command": False,
        "checkpoint_file_sha256": sha256_file(model_path),
        "checkpoint_state_sha256": model_state_digest(bundle),
        "feature_file_sha256": sha256_file(feature_path),
        "prediction_content_sha256": prediction_content_digest(records),
        "prediction_file_sha256": sha256_file(output_path),
    }
    write_json(output_path.with_suffix(output_path.suffix + ".json"), metadata)
    return metadata


def _subset_vault(vault: LabelVault, records: Sequence[PredictionRecord]) -> LabelVault:
    record_ids = {record.trial_id for record in records}
    indices = [index for index, trial_id in enumerate(vault.trial_ids) if trial_id in record_ids]
    return LabelVault(
        trial_ids=tuple(vault.trial_ids[index] for index in indices),
        labels=tuple(vault.labels[index] for index in indices),
        score_eligible=(
            None
            if vault.score_eligible is None
            else tuple(vault.score_eligible[index] for index in indices)
        ),
    )


def _run_evaluate(args: argparse.Namespace) -> dict[str, object]:
    prediction_path = Path(args.predictions)
    label_path = Path(args.labels)
    output_path = Path(args.output)
    records = load_prediction_records(prediction_path)
    vault = load_label_vault(label_path)
    protocols = {record.protocol for record in records}
    if len(protocols) != 1:
        raise ValueError("prediction file contains multiple protocols")
    sessions = sorted({record.session for record in records})
    per_session: dict[str, dict[str, float | int]] = {}
    for session in sessions:
        session_records = [record for record in records if record.session == session]
        per_session[session] = evaluate_predictions(
            session_records, _subset_vault(vault, session_records)
        )
    payload: dict[str, object] = {
        "status": "completed",
        "protocol": next(iter(protocols)),
        "artifact_policy": "predict_and_observe_all_score_artifact_free_only",
        "overall": evaluate_predictions(records, vault),
        "per_session": per_session,
        "prediction_content_sha256": prediction_content_digest(records),
        "prediction_file_sha256": sha256_file(prediction_path),
        "label_file_sha256": sha256_file(label_path),
    }
    write_json(output_path, payload)
    payload["metrics_file_sha256"] = sha256_file(output_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch one explicit pipeline command."""
    args = build_parser().parse_args(argv)
    if args.command == "environment":
        result = capture_environment(Path(args.output))
    elif args.command == "prepare":
        result = _run_prepare(args)
    elif args.command == "folds":
        result = _run_folds(args)
    elif args.command == "train":
        result = train_source_model(
            feature_dir=Path(args.features_dir),
            label_dir=Path(args.labels_dir),
            target_subject=args.target_subject,
            seed=args.seed,
            output=Path(args.output),
            source_subjects=(None if args.source_subjects is None else tuple(args.source_subjects)),
            alignment=args.alignment,
            shuffle_source_labels=args.shuffle_source_labels,
        )
    elif args.command == "predict":
        result = _run_predict(args)
    elif args.command == "evaluate":
        result = _run_evaluate(args)
    else:  # pragma: no cover - argparse prevents this branch.
        raise AssertionError(f"unexpected command {args.command}")
    _display(result)
    return 0


if __name__ == "__main__":  # pragma: no cover - 入口分派，无逻辑
    # 2026-07-26：补这一段之前，`python -m mi_tta_audit.cli <任何参数>` 会静默返回 exit 0
    # 且不产任何文件（连 --help 都不打印），因为模块只被导入、main() 从未被调用。
    raise SystemExit(main())
