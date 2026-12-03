"""Reanalyze fixed fitted-cohort outputs without tuning or refitting."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from independent_validation import ROOT, HERE, original, dump, sha


def describe(values: np.ndarray) -> dict[str, object]:
    """Report descriptive paired median and conditional subject-bootstrap interval."""
    rng = np.random.default_rng(20260916)
    medians = np.median(rng.choice(values, size=(10000, len(values)), replace=True), axis=1)
    return {'n': len(values), 'median_pp': float(np.median(values) * 100),
            'ci95_pp': (np.quantile(medians, [.025, .975]) * 100).tolist(),
            'positive': int((values > 1e-12).sum()), 'zero': int((np.abs(values) <= 1e-12).sum()),
            'negative': int((values < -1e-12).sum()), 'paired_values_pp': (values * 100).tolist()}


def run(out: Path) -> None:
    """Compute every frozen subgroup/contrast and verify stored repair arithmetic."""
    state = json.loads((HERE / 'STATE.json').read_text())
    assert sha(HERE / 'PLAN.md') == state['plan_sha256']
    for path, digest in json.loads((HERE / 'frozen_files.json').read_text()).items():
        assert sha(Path(path)) == digest, path
    grid = json.loads((original.STUDY / 'artifacts/metrics/replication_eegmmidb_full_2026-07-27.json').read_text())
    repair = json.loads((ROOT / 'experiments/results/r0002_ER_full_2026-09-06/metrics.json').read_text())
    e1 = json.loads((ROOT / 'experiments/results/r0004_E1_full_2026-09-07/metrics.json').read_text())
    values = {}
    for backbone in original.BACKBONES:
        rmap = {r['subject']: r for r in repair['per_subject'] if r['backbone'] == backbone}
        gmap = {(r['outer_target'], r['operator']): r['metrics']['balanced_accuracy'] for r in grid['rows'] if r['backbone'] == backbone and r['protocol'] == 'P1_strict_past_ea'}
        assert set(rmap) == set(range(1, 39))
        values[f'repair_{backbone}'] = np.asarray([rmap[s]['correct']['balanced_accuracy'] - rmap[s]['wrong']['balanced_accuracy'] for s in range(1, 39)])
        np.testing.assert_allclose(values[f'repair_{backbone}'], [rmap[s]['paired_diff'] for s in range(1, 39)], atol=1e-14)
        values[f'training_{backbone}'] = np.asarray([gmap[s, 'ea_per_subject'] - gmap[s, 'ea_pooled'] for s in range(1, 39)])
    for kind in ('training', 'repair'):
        values[f'{kind}_interaction_mdm_minus_ts'] = values[f'{kind}_mdm_lwf_riemann'] - values[f'{kind}_tangentspace_logreg']
    groups = {'original9_in_full38_models': np.arange(9), 'added29_in_full38_models': np.arange(9, 38), 'all38': np.arange(38)}
    result = {group: {key: describe(vector[idx]) for key, vector in values.items()} for group, idx in groups.items()}
    recomputed = original.aggregate(e1['per_run'])
    assert recomputed == e1['summary']
    dump(out / 'metrics.json', {'plan_sha256': state['plan_sha256'], 'seed': 20260916,
                              'bootstrap_draws': 10000, 'conditional_on_fixed_fitted_models': True,
                              'original_E1_summary_recomputed_exactly': True,
                              'original_E1_summary': recomputed, 'groups': result,
                              'verdict': 'COMPLETED_DESCRIPTIVE_POST_HOC'})
    print(json.dumps({g: {k: {'median_pp': v['median_pp'], 'ci95_pp': v['ci95_pp']} for k,v in d.items()} for g,d in result.items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out)
