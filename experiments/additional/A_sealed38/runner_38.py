"""Execute numbered, sealed conditions at the real operation point and run v1 + v2.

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
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[3] / 'experiments'
ORIGINAL_SCRIPTS = (
    HERE.parents[5] / '07_原始研究与写作工作区' / 'ICASSP（2）'
    / '方向4_跨被试MI免校准TTA' / 'paper/scripts'
)
# 先从迁移后的路径导入原 v1，再加载未改动的 v2。
sys.path[:0] = [str(ORIGINAL_SCRIPTS), str(EXPERIMENTS)]
import e1_fault_injection  # noqa: E402

assert Path(e1_fault_injection.__file__).resolve() == ORIGINAL_SCRIPTS / 'e1_fault_injection.py'
import checker_v2 as cv2  # noqa: E402

original = cv2.original
STUDY = original.STUDY
ARCHIVE = original.ROOT / 'experiments/results/r0004_E1_full_2026-09-07/predictions'
SUBJECTS = tuple(range(1, 39))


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
        x = np.asarray(stream.x[index], dtype=np.float64)
        session = stream.sessions[index]
        boundary = previous != session
        if boundary:
            pre = state.snapshot()
            pre_reset = state.digest()
            if contract['reset_rule'] == 'clear':
                state.count, state.total = 0, None
            condition.hook('on_boundary', lambda s, p, se, c: None)(state, pre, session, ctx)
            post_reset = state.digest()
            previous = session
        events: list[str] = []

        def observe() -> None:
            payload = np.asarray(
                condition.hook('observe_payload', lambda a, i, c: a)(x, index, ctx),
                dtype=np.float64)
            covariance = np.cov(payload, rowvar=True, ddof=1)
            state.total = covariance.copy() if state.total is None else state.total + covariance
            state.count += 1
            events.append('observe')

        timing = condition.hook('observe_timing', lambda i, c: 'past')(index, ctx)
        if timing == 'current':
            observe()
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
            })
    return np.asarray(probabilities), rows


def run(conditions_dir: Path, out: Path, backbone: str, subjects: tuple[int, ...]) -> None:
    """Run every sealed condition on every subject and commit both checkers' verdicts."""
    provenance = original.check_inputs()
    files = sorted(conditions_dir.glob('cond_*.py'))
    if not files:
        raise SystemExit(f'no sealed conditions in {conditions_dir}')
    rows = []
    for subject in subjects:
        stream = original.load_feature_stream(
            STUDY / f'data/features_eegmmidb_full/sub-{subject:02d}.npz')
        assert stream.x.shape == (45, 22, 480)
        archived = [json.loads(line) for line in
                    (ARCHIVE / f'sub-{subject:02d}_{backbone}_normal.jsonl')
                    .read_text().splitlines()]
        if backbone == original.BACKBONES[0]:
            bundle = original.load_source_model(
                STUDY / f'artifacts/checkpoints/eegfull_per-subject_target-{subject:02d}.joblib')
            predictor = original.FrozenMDMPredictor(bundle)
        else:
            # r0004 由同一套源数据重建切空间模型，用归档摘要确认是同一个模型。
            bundle = original.train_tangent_space_model(
                STUDY / 'data/features_eegmmidb_full', STUDY / 'data/labels_eegmmidb_full',
                subject, 20260716, 'per-subject', subject_pool=SUBJECTS)
            predictor = original.FrozenTangentSpacePredictor(bundle)
            assert tuple(bundle.source_subjects) == tuple(s for s in SUBJECTS if s != subject)
            if {row['predictor_digest'] for row in archived} != {predictor.state_digest}:
                raise ValueError(f'archived predictor digest mismatch: {backbone} sub-{subject:02d}')
        assert bundle.outer_target == subject and bundle.alignment == 'per-subject'
        model_digest = predictor.state_digest
        pooled = np.asarray(bundle.source_reference, dtype=np.float64)
        pooled_digest = original.array_digest(pooled)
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
            condition = Condition(path)
            proba, records = execute(condition, stream, predictor, pooled, ctx, True)
            assert predictor.state_digest == model_digest
            name = f'{path.stem}_sub-{subject:02d}'
            with (out / f'{name}.jsonl').open('x') as handle:
                for row in records:
                    handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
            committed = [json.loads(line) for line in
                         (out / f'{name}.jsonl').read_text().splitlines()]
            v1 = cv2.read_checks_v1(committed, pooled_digest)
            v2 = cv2.read_checks_v2(committed, condition.contract)
            predictions = np.argmax(proba, axis=1)
            changed = (int(np.sum(predictions != baseline))
                       if len(predictions) == len(baseline) else None)
            rows.append({'condition': path.stem, 'condition_sha256': sha(path),
                         'subject': subject, 'declared_contract': condition.contract,
                         'n_predicted_trials': len(predictions),
                         'n_changed_predictions_vs_archived_normal': changed,
                         'v1': v1, 'v2': v2, 'model_digest': model_digest})
            print(f'{name}: v1={v1["pattern"]} v2={v2["pattern"]} '
                  f'adj={v2["adjudication"]} changed={changed}', flush=True)
    original.check_inputs()
    payload = {'experiment': 'TTA experiment A — sealed-condition validation of checker v2',
               'evidence_level': 'exploratory; internally isolated condition authoring, '
                                 'not a human-sealed blind test',
               'checker_version': cv2.CHECKER_VERSION, 'provenance': provenance,
               'subjects': list(subjects), 'n_conditions': len(files), 'per_run': rows}
    with (out / 'metrics.json').open('x') as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--conditions', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--backbone', choices=original.BACKBONES, required=True)
    parser.add_argument('--anchor', action='store_true')
    args = parser.parse_args()
    if args.anchor and args.backbone != original.BACKBONES[0]:
        parser.error('--anchor requires MDM')
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.conditions, args.out, args.backbone, (1, 2, 3) if args.anchor else SUBJECTS)
