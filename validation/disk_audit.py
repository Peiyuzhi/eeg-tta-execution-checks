"""Read-only audit of r0003 saved operands; no new predictions or model calls."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from independent_validation import HERE, original, sha, dump


def run(out: Path) -> None:
    """Recompute reference deviations in the actual float64 arithmetic domain."""
    state = json.loads((HERE/'STATE.json').read_text())
    assert sha(HERE/'PLAN.md') == state['plan_sha256']
    for path, digest in json.loads((HERE/'frozen_files.json').read_text()).items():
        assert sha(Path(path)) == digest, path
    source = HERE/'experiments/results/r0003_full'
    metrics = json.loads((source/'metrics.json').read_text())
    audit_rows = []
    source_hashes = {str(source/'metrics.json'):sha(source/'metrics.json')}
    for row in metrics['per_run']:
        subject, arm = row['subject'], row['arm']
        name = f'sub-{subject:02d}_{arm}'
        trace_file = source/f'{name}.jsonl'
        operand_file = source/f'{name}_operands.npz'
        source_hashes[str(trace_file)] = sha(trace_file)
        source_hashes[str(operand_file)] = sha(operand_file)
        trace = [json.loads(line) for line in trace_file.read_text().splitlines()]
        stream = original.load_feature_stream(original.STUDY/f'data/features_eegmmidb_full/sub-{subject:02d}.npz')
        bundle = original.load_source_model(original.STUDY/f'artifacts/checkpoints/eegfull_per-subject_target-{subject:02d}.joblib')
        pooled = np.asarray(bundle.source_reference, dtype=np.float64)
        total = None
        count = 0
        previous = None
        relative_errors = []
        max_binding_error = 0.0
        with np.load(operand_file, allow_pickle=False) as saved:
            for index, record in enumerate(trace):
                assert record['trial_id'] == stream.trial_ids[index]
                assert record['session'] == stream.sessions[index]
                if previous != record['session']:
                    total, count = None, 0
                    previous = record['session']
                x = np.asarray(stream.x[index], dtype=np.float64)
                r, w, y = saved['R'][index], saved['W'][index], saved['Y'][index]
                for operand, key in ((r,'applied_reference_sha256'),(w,'whitener_sha256'),(x,'input_sha256'),(y,'output_sha256')):
                    assert original.array_digest(operand) == record[key]
                np.testing.assert_array_equal(y, w@x)
                vals, vecs = np.linalg.eigh((r+r.T)/2)
                floor = 1e-7 * max(float(np.trace(r))/len(r),np.finfo(float).tiny)
                expected_w = (vecs*np.maximum(vals,floor)**-.5)@vecs.T
                np.testing.assert_allclose(w, expected_w,rtol=1e-8,atol=1e-8)
                max_binding_error = max(max_binding_error,float(np.max(np.abs(w-expected_w))))
                expected = pooled if count == 0 else total/count
                relative_errors.append(float(np.linalg.norm(r-expected)/max(np.linalg.norm(expected),np.finfo(float).tiny)))
                # 与真实操作数一致：先 float64 再去均值和乘法，修正旧辅助审计 float32 域。
                centered = x-x.mean(axis=1,keepdims=True)
                cov = centered@centered.T/(x.shape[1]-1)
                total = cov.copy() if total is None else total+cov
                count += 1
        checks = original.read_checks(trace, original.array_digest(pooled))
        assert checks == row['checks']
        n_deviations = int(np.sum(np.asarray(relative_errors)>1e-8))
        if arm == 'normal':
            assert n_deviations == 0
        audit_rows.append({'subject':subject,'arm':arm,'checks':checks,
                           'n_reference_deviations_over_1e_8':n_deviations,
                           'relative_reference_errors':relative_errors,
                           'max_W_binding_absolute_error':max_binding_error,
                           'all_Y_equal_WX':True,'all_operand_hashes_match':True,
                           'score':row['score'],
                           'n_changed_predictions_vs_normal':row['n_changed_predictions_vs_normal'],
                           'max_probability_change_vs_normal':row['max_probability_change_vs_normal']})
    dump(out/'source_hashes.json',source_hashes)
    dump(out/'metrics.json',{'source_run':'r0003','source_metrics_sha256':sha(source/'metrics.json'),
                            'plan_sha256':state['plan_sha256'],'n_runs':len(audit_rows),
                            'correction':'Only auxiliary expected-reference arithmetic changed float32 to actual float64. Saved predictions, R/W/Y and frozen check outputs unchanged; no inference rerun.',
                            'per_run':audit_rows,'anchors':metrics['anchors'],'verdict':'ALL_OPERAND_AND_NORMAL_ANCHORS_VERIFIED'})
    print(json.dumps([{k:r[k] for k in ('subject','arm','n_reference_deviations_over_1e_8','n_changed_predictions_vs_normal')} for r in audit_rows],indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);run(p.parse_args().out)
