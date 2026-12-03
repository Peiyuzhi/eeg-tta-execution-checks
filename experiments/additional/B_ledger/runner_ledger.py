"""Execute numbered, sealed conditions at the real operation point and run v1, v2 and R5.

The integrator runs this without reading the condition modules. Each module supplies a
public DECLARED_CONTRACT and optional hidden hooks; the runner never passes a fault
identity to the witness or to either checker.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import eigh

from checker_v3_ledger import read_checks_r5

HERE = Path(__file__).resolve().parent
T = HERE.parents[3]
O = (Path.home() / 'Desktop/ICASSP2027/07_原始研究与写作工作区/ICASSP（2）'
     / '方向4_跨被试MI免校准TTA')
# 先从迁移后的研究仓导入 v1，保持 v2 和条件文件原样。
sys.path[:0] = [str(O / 'paper/scripts'), str(T / 'experiments')]
import e1_fault_injection  # noqa: E402
import checker_v2 as cv2  # noqa: E402

original = cv2.original
STUDY = original.STUDY
ARCHIVE = original.ROOT / 'experiments/results/r0004_E1_full_2026-09-07/predictions'
COHORT = tuple(range(1, 39))
TS_SEED = 20260716
BACKBONES = original.BACKBONES


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def whitening(reference: np.ndarray) -> np.ndarray:
    """EA whitener computed independently of the original alignment module."""
    symmetric = (reference + reference.T) / 2
    values, vectors = eigh(symmetric, driver='evr')
    floor = 1e-7 * max(float(np.trace(symmetric)) / len(symmetric), np.finfo(float).tiny)
    return (vectors * np.maximum(values, floor) ** -0.5) @ vectors.T


class AdapterState:
    """Running EA buffer; the only state the witness is allowed to read."""

    def __init__(self) -> None:
        self.count = 0
        self.total: np.ndarray | None = None

    def snapshot(self) -> tuple[int, np.ndarray | None]:
        return self.count, None if self.total is None else self.total.copy()

    def restore(self, snap: tuple[int, np.ndarray | None]) -> None:
        self.count, self.total = snap[0], None if snap[1] is None else snap[1].copy()

    def digest(self) -> str:
        total = None if self.total is None else original.array_digest(self.total)
        return cv2.state_digest(self.count, total)


def contract_reference(state: AdapterState, contract: dict[str, str],
                       pooled: np.ndarray, channels: int) -> np.ndarray:
    """Second, independent read: what the declared contract implies for this state."""
    if state.count == 0:
        return np.eye(channels) if contract['cold_start'] == 'identity' else pooled.copy()
    return state.total / state.count


class Condition:
    """Thin wrapper so a missing hook means 'behave as the contract declares'."""

    def __init__(self, path: Path) -> None:
        spec = importlib.util.spec_from_file_location(f'sealed_{path.stem}', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.module = module
        self.path = path
        self.contract = dict(module.DECLARED_CONTRACT)

    def hook(self, name: str, default: Any) -> Any:
        return getattr(self.module, name, default)


def execute(condition: Condition, stream: Any, predictor: Any, pooled: np.ndarray,
            ctx: dict[str, Any], record: bool) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Run one condition; hooks may alter state, reference, payload, timing or plan."""
    contract = condition.contract
    channels = int(stream.x.shape[1])
    plan = list(condition.hook('stream_plan', lambda n, c: list(range(n)))(len(stream.x), ctx))
    state = AdapterState()
    previous = None
    rows: list[dict[str, Any]] = []
    probabilities = []
    post_reset = None
    for step, index in enumerate(plan):
        observations: list[dict[str, str]] = []
        x = np.asarray(stream.x[index], dtype=np.float64)
        session = stream.sessions[index]
        boundary = previous != session
        ledger_cleared = boundary and contract['reset_rule'] == 'clear'
        if boundary:
            pre = state.snapshot()
            pre_reset = state.digest()
            if ledger_cleared:
                state.count, state.total = 0, None
            condition.hook('on_boundary', lambda s, p, se, c: None)(state, pre, session, ctx)
            post_reset = state.digest()
            previous = session
        events: list[str] = []

        def observe() -> None:
            payload = np.asarray(
                condition.hook('observe_payload', lambda a, i, c: a)(x, index, ctx),
                dtype=np.float64)
            # 取协方差入口的实际载荷摘要，避开钩子之前的 x。
            payload_digest = original.array_digest(payload)
            covariance = np.cov(payload, rowvar=True, ddof=1)
            state.total = covariance.copy() if state.total is None else state.total + covariance
            state.count += 1
            events.append('observe')
            observations.append({'trial_id': stream.trial_ids[index],
                                 'payload_sha256': payload_digest})

        timing = condition.hook('observe_timing', lambda i, c: 'past')(index, ctx)
        if timing == 'current':
            observe()
        n_observations_before = len(observations)
        # 见证者只读状态，独立算出合同蕴含的参考；它不知道 transform 选了哪个矩阵。
        implied = contract_reference(state, contract, pooled, channels)
        state_at_prediction = state.digest()
        applied = np.asarray(
            condition.hook('choose_reference', lambda s, r, c: r)(state, implied.copy(), ctx),
            dtype=np.float64)
        whitener = whitening(applied)
        y = whitener @ x
        proba = predictor.predict_proba(y)
        if not all(np.isfinite(v).all() for v in (applied, implied, whitener, y, proba)):
            raise ValueError('non-finite operation operand')
        probabilities.append(proba.copy())
        events.append('predict_recorded')
        at_prediction = state.count
        if timing != 'current':
            observe()
        if record:
            rows.append({
                'trial_id': stream.trial_ids[index], 'session': session, 'step': step,
                'observed_count_at_prediction': at_prediction,
                'reset_before_prediction': boundary, 'event_order': list(events),
                'applied_reference_sha256': original.array_digest(applied),
                'contract_reference_sha256': original.array_digest(implied),
                'state_digest_at_prediction': state_at_prediction,
                'post_reset_state_digest': post_reset if boundary else None,
                'pre_reset_state_digest': pre_reset if boundary else None,
                'whitener_sha256': original.array_digest(whitener),
                'input_sha256': original.array_digest(x),
                'output_sha256': original.array_digest(y),
                'prediction': int(np.argmax(proba)), 'probabilities': proba.tolist(),
                'ledger_cleared_before_prediction': ledger_cleared,
                'observations_before_prediction': observations[:n_observations_before],
                'observations_after_prediction': observations[n_observations_before:],
            })
    return np.asarray(probabilities), rows


def write_json(path: Path, payload: Any) -> None:
    with path.open('x') as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec='microseconds')


def log_first_condition(out: Path, timestamp: str) -> None:
    with (HERE / 'PROGRESS.md').open('a') as handle:
        handle.write(f'- {timestamp} 开始执行封存条件 {out.relative_to(HERE)}。\n')


def commit_input_manifest(feature_path: Path, stream: Any, out: Path) -> Path:
    # 特征文件的原始行序与采集顺序一致才接受，且在任何钩子之前提交。
    keys = list(zip(map(int, stream.runs), stream.event_samples, strict=True))
    if keys != sorted(set(keys)):
        raise ValueError(f'feature rows are not in unique acquisition order: {feature_path}')
    manifest = {
        'feature_path': str(feature_path.relative_to(original.ROOT)),
        'feature_sha256': sha(feature_path),
        'trials': [
            {'trial_id': trial_id, 'session': session,
             'input_sha256': original.array_digest(np.asarray(x, dtype=np.float64))}
            for trial_id, session, x in zip(stream.trial_ids, stream.sessions, stream.x, strict=True)
        ],
    }
    path = out / f'input_sub-{stream.subject:02d}.json'
    write_json(path, manifest)
    return path


def train_archived_ts(subjects: tuple[int, ...], out: Path) -> dict[int, Any]:
    """重训原 r0004 的源模型，所有模型必须通过原归档指纹才运行条件。"""
    grid_path = STUDY / 'artifacts/metrics/replication_eegmmidb_full_2026-07-27.json'
    anchors = {
        row['outer_target']: row['checkpoint_state_sha256']
        for row in json.loads(grid_path.read_bytes())['rows']
        if row['operator'] == 'ea_per_subject' and row['backbone'] == BACKBONES[1]
        and row['protocol'] == 'P1_strict_past_ea'
    }
    models = {}
    with (out / 'model_anchors.jsonl').open('x') as report:
        for subject in subjects:
            start = time.perf_counter()
            bundle = original.train_tangent_space_model(
                STUDY / 'data/features_eegmmidb_full', STUDY / 'data/labels_eegmmidb_full',
                subject, TS_SEED, 'per-subject', subject_pool=COHORT)
            predictor = original.FrozenTangentSpacePredictor(bundle)
            digest = predictor.state_digest
            archived_path = ARCHIVE / f'sub-{subject:02d}_{BACKBONES[1]}_normal.jsonl'
            archived = [json.loads(line) for line in archived_path.read_text().splitlines()]
            archive_digests = sorted({row['predictor_digest'] for row in archived})
            matched = (digest == anchors[subject] and archive_digests == [digest]
                       and tuple(bundle.source_subjects) == tuple(s for s in COHORT if s != subject)
                       and bundle.outer_target == subject and bundle.alignment == 'per-subject')
            report.write(json.dumps({
                'subject': subject, 'actual': digest, 'grid': anchors[subject],
                'r0004': archive_digests, 'matched': matched,
                'seconds': time.perf_counter() - start,
            }) + '\n')
            report.flush()
            if not matched:
                raise ValueError(f'TS model anchor mismatch: subject {subject}')
            models[subject] = (bundle, predictor)
    return models


def run(out: Path, backbone: str, subjects: tuple[int, ...]) -> None:
    start = now()
    provenance = original.check_inputs()
    files = sorted((T / 'experiments/sealed_conditions').glob('cond_*.py'))
    if len(files) != 16:
        raise ValueError(f'expected 16 sealed conditions, got {len(files)}')
    ts_models = train_archived_ts(subjects, out) if backbone == BACKBONES[1] else {}
    first_condition_at = None
    rows = []
    for subject in subjects:
        feature_path = STUDY / f'data/features_eegmmidb_full/sub-{subject:02d}.npz'
        stream = original.load_feature_stream(feature_path)
        assert stream.x.shape == (45, 22, 480) and stream.subject == subject
        manifest_path = commit_input_manifest(feature_path, stream, out)
        input_trials = json.loads(manifest_path.read_bytes())['trials']
        if backbone == BACKBONES[0]:
            bundle = original.load_source_model(
                STUDY / f'artifacts/checkpoints/eegfull_per-subject_target-{subject:02d}.joblib')
            assert bundle.outer_target == subject and bundle.alignment == 'per-subject'
            predictor = original.FrozenMDMPredictor(bundle)
        else:
            bundle, predictor = ts_models[subject]
        model_digest = predictor.state_digest
        pooled = np.asarray(bundle.source_reference, dtype=np.float64)
        pooled_digest = original.array_digest(pooled)
        archived = [json.loads(line) for line in
                    (ARCHIVE / f'sub-{subject:02d}_{backbone}_normal.jsonl')
                    .read_text().splitlines()]
        if ([r['trial_id'] for r in archived] != list(stream.trial_ids)
                or any(r['predictor_digest'] != model_digest for r in archived)):
            raise ValueError(f'archive input/model mismatch: {subject} {backbone}')
        baseline = np.asarray([r['prediction'] for r in archived])
        foreign = original.load_feature_stream(
            STUDY / f'data/features_eegmmidb_full/sub-{(subject % 3) + 10:02d}.npz')
        fx = np.asarray(foreign.x[:15], dtype=np.float64)
        ctx = {'pooled': pooled.copy(), 'n_channels': int(stream.x.shape[1]),
               'n_trials': int(stream.x.shape[0]), 'np': np,
               'foreign_trials': fx,
               'foreign_covariance_sum': sum(np.cov(t, rowvar=True, ddof=1) for t in fx),
               'foreign_count': len(fx)}
        for path in files:
            if first_condition_at is None:
                first_condition_at = now()
                log_first_condition(out, first_condition_at)
            condition = Condition(path)
            proba, records = execute(condition, stream, predictor, pooled, ctx, True)
            assert predictor.state_digest == model_digest
            name = f'{path.stem}_sub-{subject:02d}'
            contract_path = out / f'{name}.contract.json'
            write_json(contract_path, condition.contract)
            contract = json.loads(contract_path.read_bytes())
            with (out / f'{name}.jsonl').open('x') as handle:
                for row in records:
                    handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
            committed = [json.loads(line) for line in
                         (out / f'{name}.jsonl').read_text().splitlines()]
            v1 = cv2.read_checks_v1(committed, pooled_digest)
            v2 = cv2.read_checks_v2(committed, contract)
            r5 = read_checks_r5(committed, input_trials, contract)
            combined = 'EXECUTION_FAULT' if r5['triggered'] else v2['adjudication']
            predictions = np.argmax(proba, axis=1)
            changed = (int(np.sum(predictions != baseline))
                       if len(predictions) == len(baseline) else None)
            rows.append({'condition': path.stem, 'condition_sha256': sha(path),
                         'subject': subject, 'declared_contract': contract,
                         'records': f'{name}.jsonl', 'contract_file': contract_path.name,
                         'input_manifest': manifest_path.name,
                         'n_predicted_trials': len(predictions),
                         'n_changed_predictions_vs_archived_normal': changed,
                         'v1': v1, 'v2': v2, 'r5': r5,
                         'v2_plus_r5_adjudication': combined, 'model_digest': model_digest})
            print(f'{name}: v1={v1["pattern"]} v2={v2["pattern"]} '
                  f'adj={v2["adjudication"]} R5={r5["triggered"]} changed={changed}', flush=True)
    original.check_inputs()
    write_json(out / 'metrics.json', {
        'experiment': 'ICASSP 15696 rebuttal B',
        'evidence_level': 'post hoc mechanism check using existing sealed conditions',
        'checker_version': cv2.CHECKER_VERSION, 'provenance': provenance,
        'started_at': start, 'first_sealed_condition_at': first_condition_at, 'ended_at': now(),
        'backbone': backbone, 'subjects': list(subjects), 'n_conditions': len(files),
        'per_run': rows,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--backbone', choices=BACKBONES, required=True)
    parser.add_argument('--regression', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(HERE / 'out'):
        parser.error('--out must be within the experiment out/ directory')
    if args.regression and args.backbone != BACKBONES[0]:
        parser.error('--regression requires MDM')
    out.mkdir(parents=True, exist_ok=True)
    run(out, args.backbone, (1, 2, 3) if args.regression else COHORT)
