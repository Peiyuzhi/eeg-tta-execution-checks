"""Collect Fig.2 panel data from committed run outputs and archived source data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SRC = BASE / 'evidence/paper'

# 面板 c 的行顺序：先合法条件，再故障家族；标签只用名词短语。
KNOWN_ROWS = [
    ('cond_k01_normal', 'faithful', 'legitimate'),
    ('cond_k07_legit_d1', 'declared D1', 'legitimate'),
    ('cond_k08_legit_identity_coldstart', 'identity cold start', 'legitimate'),
    ('cond_k09_legit_continuous', 'continuous buffer', 'legitimate'),
    ('cond_k02_pooled', 'pooled substitution', 'fault'),
    ('cond_k03_no_reset', 'missed reset', 'fault'),
    ('cond_k04_observe_first', 'observe first', 'fault'),
    ('cond_k06_partial_reset', 'partial reset', 'fault'),
    ('cond_k05_identity', 'identity reference', 'fault'),
]


def panel_a(run: Path, subject: int) -> dict:
    """Per-trial agreement with the faithful run, for three conditions."""
    def preds(stem: str) -> list[int]:
        path = run / f'{stem}_sub-{subject:02d}.jsonl'
        return [json.loads(line)['prediction'] for line in path.read_text().splitlines()]

    def sessions(stem: str) -> list[bool]:
        path = run / f'{stem}_sub-{subject:02d}.jsonl'
        return [json.loads(line)['reset_before_prediction'] for line in path.read_text().splitlines()]

    base = preds('cond_k01_normal')
    rows = []
    for stem, label in (('cond_k01_normal', 'faithful'),
                        ('cond_k06_partial_reset', 'partial reset'),
                        ('cond_k05_identity', 'identity reference')):
        p = preds(stem)
        rows.append({'label': label, 'changed': [int(a != b) for a, b in zip(p, base)]})
    boundaries = [i for i, b in enumerate(sessions('cond_k01_normal')) if b and i > 0]
    return {'subject': subject, 'n_trials': len(base), 'rows': rows, 'boundaries': boundaries}


def panel_b() -> dict:
    """Paired per-subject balanced accuracy for the frozen training contrast."""
    grid = json.loads((SRC / 'replication_eegmmidb_cached38_statistical_repair_2026-08-02.json').read_text())
    out = {}
    for entry in grid['paired_tests_holm_corrected']:
        if entry['comparison'] != 'per-subject vs pooled (P1)':
            continue
        name = 'MDM' if entry['backbone'] == 'mdm_lwf_riemann' else 'TS'
        out[name] = {
            'pooled': [v['right_balanced_accuracy'] * 100 for v in entry['subject_level_values']],
            'per_subject': [v['left_balanced_accuracy'] * 100 for v in entry['subject_level_values']],
            'median_pp': entry['median_delta'] * 100,
            'ci_pp': [c * 100 for c in entry['bootstrap_median_ci95']],
            'n_positive': entry['n_positive_differences'], 'n_subjects': entry['n_subjects'],
        }
    return out


def panel_c(runs: list[Path], rows: list[tuple[str, str, str]]) -> list[dict]:
    """Subjects adjudicated as an execution fault by each checker, per family."""
    per = {}
    for run in runs:
        for r in json.loads((run / 'metrics.json').read_text())['per_run']:
            per.setdefault(r['condition'], []).append(r)
    out = []
    for stem, label, kind in rows:
        entries = per.get(stem)
        if not entries:
            continue
        v1 = sum(any(e['v1']['pattern']) for e in entries)
        v2 = sum(e['v2']['adjudication'] == 'EXECUTION_FAULT' for e in entries)
        n = len(entries)
        out.append({'label': label, 'kind': kind, 'n': n, 'v1': v1, 'v2': v2,
                    'v1_state': _state(kind, v1, n), 'v2_state': _state(kind, v2, n)})
    return out


def _state(kind: str, flagged: int, n: int) -> str:
    """Correct / miss / false alarm relative to the declared contract."""
    if kind == 'fault':
        return 'correct' if flagged == n else 'miss'
    return 'correct' if flagged == 0 else 'false alarm'


if __name__ == '__main__':
    sealed = BASE / 'experiments/results/a0003_sealed/family_summary.json'
    if sealed.exists():
        # 面板 c 用封存集，单位是故障家族（解盲后由 unseal_analysis.py 汇总）。
        rows_c = json.loads(sealed.read_text())['panel_c_rows']
    else:
        rows_c = panel_c([BASE / 'experiments/results/a0002_known'], KNOWN_ROWS)
    data = {'panel_a': panel_a(BASE / 'experiments/results/a0002_known', 1),
            'panel_b': panel_b(),
            'panel_c': rows_c}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + '\n')
    print('wrote', out)
    for r in data['panel_c']:
        print(f"  {r['label']:22s} {r['kind']:11s} v1={r['v1']}/{r['n']} ({r['v1_state']:11s}) "
              f"v2={r['v2']}/{r['n']} ({r['v2_state']})")
    for k, v in data['panel_b'].items():
        print(f"  {k}: median {v['median_pp']:.2f} pp CI {v['ci_pp'][0]:.2f} {v['ci_pp'][1]:.2f} "
              f"pos {v['n_positive']}/{v['n_subjects']}")
    print('  panel a changed:', [(r['label'], sum(r['changed'])) for r in data['panel_a']['rows']],
          'boundaries', data['panel_a']['boundaries'])
