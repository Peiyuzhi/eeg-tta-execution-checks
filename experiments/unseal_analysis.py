"""Join sealed-run verdicts with the unseal key and report detection by family.

The independent unit is the fault family. Three subjects inside one family are three
repetitions of that family, not three families; no population rate is estimated.
"""
from __future__ import annotations

import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]

# 解盲后写入：条件 → (家族, 家族所属的「故障触及什么」分组, 是否合规条件)
KEY = {
    'cond_01_kappa':   ('new:scaled-reference',        'reference',   False),
    'cond_02_delta':   ('faithful',                    'compliant',   True),
    'cond_03_sigma':   ('known:missed-reset',          'boundary',    False),
    'cond_04_alpha':   ('legitimate:D1',               'compliant',   True),
    'cond_05_upsilon': ('new:repeated-observation',    'ledger',      False),
    'cond_06_theta':   ('known:identity-reference',    'reference',   False),
    'cond_07_omicron': ('faithful',                    'compliant',   True),
    'cond_08_beta':    ('new:foreign-trial-injection', 'ledger',      False),
    'cond_09_rho':     ('known:partial-reset',         'boundary',    False),
    'cond_10_zeta':    ('legitimate:identity-cold',    'compliant',   True),
    'cond_11_lambda':  ('new:stale-reference',         'reference',   False),
    'cond_12_psi':     ('known:pooled-substitution',   'reference',   False),
    'cond_13_nu':      ('legitimate:continuous',       'compliant',   True),
    'cond_14_iota':    ('new:stream-omission',         'ledger',      False),
    'cond_15_chi':     ('known:observe-first',         'order',       False),
    'cond_16_tau':     ('new:foreign-state-seed',      'boundary',    False),
}
GROUP_LABEL = {'compliant': 'declared-compliant', 'reference': 'reference substitution',
               'boundary': 'boundary state', 'order': 'event order',
               'ledger': 'observation ledger'}
GROUP_ORDER = ['compliant', 'reference', 'boundary', 'order', 'ledger']


def summarize(runs: list[dict]) -> dict:
    by_condition: dict[str, list[dict]] = {}
    for r in runs:
        by_condition.setdefault(r['condition'], []).append(r)

    families: dict[str, dict] = {}
    for cond, entries in by_condition.items():
        family, group, compliant = KEY[cond]
        f = families.setdefault(family, {'group': group, 'compliant': compliant,
                                         'conditions': 0, 'runs': 0, 'v1': 0, 'v2': 0,
                                         'changed': []})
        f['conditions'] += 1
        f['runs'] += len(entries)
        f['v1'] += sum(any(e['v1']['pattern']) for e in entries)
        f['v2'] += sum(e['v2']['adjudication'] == 'EXECUTION_FAULT' for e in entries)
        f['changed'] += [e['n_changed_predictions_vs_archived_normal'] for e in entries]

    fault = {k: v for k, v in families.items() if not v['compliant']}
    good = {k: v for k, v in families.items() if v['compliant']}

    def detected(f: dict, key: str) -> bool:
        return f[key] == f['runs']

    summary = {
        'n_conditions': len(by_condition), 'n_runs': len(runs),
        'n_fault_families': len(fault), 'n_compliant_families': len(good),
        'v1_families_detected': sum(detected(f, 'v1') for f in fault.values()),
        'v2_families_detected': sum(detected(f, 'v2') for f in fault.values()),
        'v1_families_false_alarm': sum(f['v1'] > 0 for f in good.values()),
        'v2_families_false_alarm': sum(f['v2'] > 0 for f in good.values()),
        'v1_fault_runs_flagged': sum(f['v1'] for f in fault.values()),
        'v2_fault_runs_flagged': sum(f['v2'] for f in fault.values()),
        'n_fault_runs': sum(f['runs'] for f in fault.values()),
        'v1_compliant_runs_flagged': sum(f['v1'] for f in good.values()),
        'v2_compliant_runs_flagged': sum(f['v2'] for f in good.values()),
        'n_compliant_runs': sum(f['runs'] for f in good.values()),
        'missed_by_both': sorted(k for k, f in fault.items()
                                 if not detected(f, 'v1') and not detected(f, 'v2')),
        'new_families': sorted(k for k in fault if k.startswith('new:')),
        'new_families_v2_detected': sorted(k for k, f in fault.items()
                                           if k.startswith('new:') and detected(f, 'v2')),
    }

    # 面板 c：按「故障触及什么」分组，单位是家族而不是被试。
    rows = []
    for group in GROUP_ORDER:
        members = [f for f in families.values() if f['group'] == group]
        n = len(members)
        v1 = sum(detected(f, 'v1') if not f['compliant'] else (f['v1'] > 0) for f in members)
        v2 = sum(detected(f, 'v2') if not f['compliant'] else (f['v2'] > 0) for f in members)
        kind = 'legitimate' if group == 'compliant' else 'fault'
        rows.append({'label': GROUP_LABEL[group], 'kind': kind, 'n': n, 'v1': v1, 'v2': v2,
                     'v1_state': _state(kind, v1, n), 'v2_state': _state(kind, v2, n)})
    return {'summary': summary, 'families': families, 'panel_c_rows': rows}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', type=Path, default=BASE / 'experiments/results/a0003_sealed/metrics.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    data = summarize(json.loads(args.metrics.read_text())['per_run'])
    with args.out.open('x') as handle:
        handle.write(json.dumps(data, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps(data['summary'], indent=1, ensure_ascii=False))


def _state(kind: str, flagged: int, n: int) -> str:
    if kind == 'fault':
        return 'correct' if flagged == n else 'miss'
    return 'correct' if flagged == 0 else 'false alarm'


if __name__ == '__main__':
    main()
