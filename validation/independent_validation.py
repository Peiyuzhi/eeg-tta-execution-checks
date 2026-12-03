"""Execute a fixed, same-cohort operation-point validation through exp-runner."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
ROOT = Path('/Users/peiyu_zhi/Desktop/论文/ICASSP（2）/方向4_跨被试MI免校准TTA')
sys.path.insert(0, str(ROOT / 'paper/scripts'))
import e1_fault_injection as original

ARMS = ('normal', 'pooled', 'no_reset', 'observe_first', 'identity', 'partial_reset')
SUBJECTS = (1, 2, 3)


def sha(path: Path) -> str:
    """Hash materialized bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, value: Any) -> None:
    """Write new JSON evidence without replacing an existing file."""
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def whitening(reference: np.ndarray) -> np.ndarray:
    """Compute EA independently from the original alignment module."""
    symmetric = (reference + reference.T) / 2
    eigenvalues, vectors = eigh(symmetric, driver='evr')
    floor = 1e-7 * max(float(np.trace(symmetric)) / len(symmetric), np.finfo(float).tiny)
    return (vectors * np.maximum(eigenvalues, floor) ** -0.5) @ vectors.T


class Witness:
    """Capture actual operation operands without receiving any arm identity."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.references: list[np.ndarray] = []
        self.whiteners: list[np.ndarray] = []
        self.outputs: list[np.ndarray] = []

    def capture(self, reference: np.ndarray, whitener: np.ndarray, x: np.ndarray,
                y: np.ndarray, row: dict[str, Any]) -> None:
        """Copy operands and the directly observed events at the operation point."""
        self.references.append(reference.copy())
        self.whiteners.append(whitener.copy())
        self.outputs.append(y.copy())
        self.rows.append({**row, 'applied_reference_sha256': original.array_digest(reference),
                          'whitener_sha256': original.array_digest(whitener),
                          'input_sha256': original.array_digest(x),
                          'output_sha256': original.array_digest(y)})


def execute(stream: Any, predictor: Any, pooled: np.ndarray, arm: str,
            witness: Witness | None) -> np.ndarray:
    """Run an independently implemented strict-past contract or fixed fault."""
    total: np.ndarray | None = None
    count = 0
    previous = None
    probabilities = []
    for index, raw in enumerate(stream.x):
        x = np.asarray(raw, dtype=np.float64)
        session = stream.sessions[index]
        boundary = previous != session
        if boundary:
            if arm != 'no_reset':
                count = 0
                if arm != 'partial_reset':
                    total = None
            previous = session
        events: list[str] = []

        def observe() -> None:
            nonlocal count, total
            # np.cov 独立计算经验协方差；不调用原 alignment 实现。
            covariance = np.cov(x, rowvar=True, ddof=1)
            total = covariance.copy() if total is None else total + covariance
            count += 1
            events.append('observe')

        if arm == 'observe_first':
            observe()
        reference = pooled.copy() if count == 0 else total / count
        if arm == 'pooled':
            reference = pooled.copy()
        elif arm == 'identity' and count > 0:
            reference = np.eye(x.shape[0], dtype=np.float64)
        whitener = whitening(reference)
        y = whitener @ x
        proba = predictor.predict_proba(y)
        if not all(np.isfinite(v).all() for v in (reference, whitener, y, proba)):
            raise ValueError('non-finite operation operand')
        probabilities.append(proba.copy())
        events.append('predict_recorded')
        at_prediction = count
        if arm != 'observe_first':
            observe()
        if witness is not None:
            witness.capture(reference, whitener, x, y, {
                'trial_id': stream.trial_ids[index], 'session': session,
                'observed_count_at_prediction': at_prediction,
                'reset_before_prediction': boundary, 'event_order': list(events),
                'prediction': int(np.argmax(proba)), 'probabilities': proba.tolist(),
            })
    return np.asarray(probabilities)


def verify_witness(witness: Witness, stream: Any, pooled: np.ndarray) -> dict[str, Any]:
    """Independently check serialized operands against strict-past references."""
    errors = []
    expected_trials = []
    previous = None
    max_multiply_error = 0.0
    max_whitening_error = 0.0
    for i, row in enumerate(witness.rows):
        if previous != row['session']:
            expected_trials = []
            previous = row['session']
        expected = pooled if not expected_trials else np.mean(expected_trials, axis=0)
        r, w, y = witness.references[i], witness.whiteners[i], witness.outputs[i]
        # 独立 numpy 分解复核实际 W 与实际 R 的绑定，不把它作为原检查器输入。
        symmetric = (r + r.T) / 2
        values, vectors = np.linalg.eigh(symmetric)
        floor = 1e-7 * max(float(np.trace(symmetric)) / len(r), np.finfo(float).tiny)
        expected_w = (vectors * np.maximum(values, floor) ** -.5) @ vectors.T
        max_whitening_error = max(max_whitening_error, float(np.max(np.abs(w - expected_w))))
        np.testing.assert_allclose(w, expected_w, rtol=1e-8, atol=1e-8)
        product = w @ stream.x[i]
        np.testing.assert_array_equal(y, product)
        max_multiply_error = max(max_multiply_error, float(np.max(np.abs(y - product))))
        errors.append(float(np.linalg.norm(r - expected) / max(np.linalg.norm(expected), np.finfo(float).tiny)))
        centered = stream.x[i] - stream.x[i].mean(axis=1, keepdims=True)
        expected_trials.append(centered @ centered.T / (stream.x[i].shape[1] - 1))
    return {'n_reference_deviations_over_1e_8': int(np.sum(np.asarray(errors) > 1e-8)),
            'relative_reference_errors': errors, 'max_Y_minus_WX': max_multiply_error,
            'max_W_binding_absolute_error': max_whitening_error}


def run(out: Path) -> None:
    """Run all frozen arms and preserve all measured outcomes."""
    state = json.loads((HERE / 'STATE.json').read_text())
    assert sha(HERE / 'PLAN.md') == state['plan_sha256']
    frozen = json.loads((HERE / 'frozen_files.json').read_text())
    for filename, digest in frozen.items():
        assert sha(Path(filename)) == digest, filename
    provenance = original.check_inputs()
    rows = []
    anchors = []
    for subject in SUBJECTS:
        stream = original.load_feature_stream(original.STUDY / f'data/features_eegmmidb_full/sub-{subject:02d}.npz')
        assert stream.x.shape == (45, 22, 480)
        bundle = original.load_source_model(original.STUDY / f'artifacts/checkpoints/eegfull_per-subject_target-{subject:02d}.joblib')
        assert bundle.outer_target == subject and bundle.alignment == 'per-subject'
        assert tuple(bundle.source_subjects) == tuple(s for s in range(1, 39) if s != subject)
        predictor = original.FrozenMDMPredictor(bundle)
        digest = predictor.state_digest
        pooled = np.asarray(bundle.source_reference, dtype=np.float64)
        normal_plain = execute(stream, predictor, pooled, 'normal', None)
        subject_rows = []
        for arm in ARMS:
            witness = Witness()
            proba = execute(stream, predictor, pooled, arm, witness)
            assert predictor.state_digest == digest
            capture_checks = verify_witness(witness, stream, pooled)
            name = f'sub-{subject:02d}_{arm}'
            with (out / f'{name}.jsonl').open('x') as handle:
                for row in witness.rows:
                    handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
            np.savez_compressed(out / f'{name}_operands.npz', R=np.asarray(witness.references),
                                W=np.asarray(witness.whiteners), Y=np.asarray(witness.outputs))
            # 原检查器从刚落盘记录读取，输入不含 arm/fault 身份。
            committed = [json.loads(line) for line in (out / f'{name}.jsonl').read_text().splitlines()]
            with np.load(out / f'{name}_operands.npz', allow_pickle=False) as saved:
                restored = Witness()
                restored.rows = committed
                restored.references = list(saved['R'])
                restored.whiteners = list(saved['W'])
                restored.outputs = list(saved['Y'])
                for i, row in enumerate(committed):
                    assert original.array_digest(saved['R'][i]) == row['applied_reference_sha256']
                    assert original.array_digest(saved['W'][i]) == row['whitener_sha256']
                    assert original.array_digest(saved['Y'][i]) == row['output_sha256']
                    assert original.array_digest(np.asarray(stream.x[i], dtype=np.float64)) == row['input_sha256']
                assert verify_witness(restored, stream, pooled) == capture_checks
            checks = original.read_checks(committed, original.array_digest(pooled))
            if arm == 'normal':
                np.testing.assert_array_equal(proba, normal_plain)
                archive = ROOT / f'experiments/results/r0004_E1_full_2026-09-07/predictions/sub-{subject:02d}_mdm_lwf_riemann_normal.jsonl'
                historical = [json.loads(line) for line in archive.read_text().splitlines()]
                assert [r['trial_id'] for r in historical] == list(stream.trial_ids)
                assert [r['session'] for r in historical] == list(stream.sessions)
                historical_proba = np.asarray([r['probabilities'] for r in historical])
                np.testing.assert_allclose(proba, historical_proba, atol=1e-8, rtol=1e-8)
                np.testing.assert_array_equal(np.argmax(proba, axis=1), [r['prediction'] for r in historical])
                anchors.append({'subject': subject, 'n_predictions': len(proba),
                                'instrumentation_bitwise_equal': True, 'archived_predictions_equal': True,
                                'max_archived_probability_error': float(np.max(np.abs(proba - historical_proba)))})
            subject_rows.append({'subject': subject, 'arm': arm, 'checks': checks,
                                 'capture_audit': capture_checks, 'model_digest': digest,
                                 'n_changed_predictions_vs_normal': int(np.sum(np.argmax(proba, axis=1) != np.argmax(normal_plain, axis=1))),
                                 'max_probability_change_vs_normal': float(np.max(np.abs(proba - normal_plain))),
                                 'predictions': np.argmax(proba, axis=1).tolist()})
            print(f'committed {name}: pattern={checks["pattern"]}; reference deviations={capture_checks["n_reference_deviations_over_1e_8"]}', flush=True)
        # 所有六臂预测已提交之后才打开 target label vault。
        vault = original.load_label_vault(original.STUDY / f'data/labels_eegmmidb_full/sub-{subject:02d}.npz')
        assert tuple(vault.trial_ids) == stream.trial_ids
        mask = np.asarray(vault.score_eligible, dtype=bool)
        for row in subject_rows:
            row['score'] = original.evaluate(np.asarray(vault.labels)[mask], np.asarray(row.pop('predictions'))[mask])
        rows.extend(subject_rows)
    summary = {}
    for arm in ARMS:
        selected = [r for r in rows if r['arm'] == arm]
        summary[arm] = {'n_runs': len(selected), 'n_any_protocol_alarm': sum(any(r['checks']['pattern']) for r in selected),
                        'n_R4_alarm': sum(r['checks']['R4_output_health']['triggered'] for r in selected),
                        'patterns': [r['checks']['pattern'] for r in selected],
                        'n_runs_with_reference_deviation': sum(r['capture_audit']['n_reference_deviations_over_1e_8'] > 0 for r in selected)}
    for filename, value in frozen.items():
        assert sha(Path(filename)) == value, f'post-run drift: {filename}'
    original.check_inputs()
    dump(out / 'metrics.json', {'experiment': 'TTA independent operation-point minimal validation',
                               'evidence_level': 'post-hoc same-cohort engineering validation; not blind external replication',
                               'plan_sha256': state['plan_sha256'], 'provenance': provenance,
                               'subjects': list(SUBJECTS), 'arms': list(ARMS), 'n_runs': len(rows),
                               'anchors': anchors, 'summary': summary, 'per_run': rows,
                               'verdict': 'COMPLETED_SCOPE_LIMITED'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.out)
