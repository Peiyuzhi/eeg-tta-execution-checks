"""Independent R5 reconstruction from committed artifacts under out/ only."""
import json
from pathlib import Path


def replay(records, manifest, contract):
    expected_ids = [item['trial_id'] for item in manifest]
    gaps = [i for i, record in enumerate(records)
            if i >= len(expected_ids) or record['trial_id'] != expected_ids[i]]
    coverage = bool(gaps) or len(records) != len(expected_ids)

    # 用完整事件历史加清零游标重建每次预测可见的观测。
    events = []
    epoch = 0
    hits = []
    for record in records:
        if record['ledger_cleared_before_prediction']:
            epoch = len(events)
        events.extend((e['trial_id'], e['payload_sha256'])
                      for e in record['observations_before_prediction'])
        reasons = []
        trial_id = record['trial_id']
        if trial_id in expected_ids:
            index = expected_ids.index(trial_id)
            trial = manifest[index]
            if record['session'] != trial['session'] or record['input_sha256'] != trial['input_sha256']:
                reasons.append('prediction_input_mismatch')
            left = index
            while left > 0 and (contract['reset_rule'] == 'continuous'
                               or manifest[left - 1]['session'] == trial['session']):
                left -= 1
            right = index if contract['budget'] == 'P1' else index + 1
            required = [(item['trial_id'], item['input_sha256']) for item in manifest[left:right]]
            if events[epoch:] != required:
                reasons.append('observation_sequence_mismatch')
        else:
            reasons.append('unknown_prediction_trial')
        if len(events) - epoch != record['observed_count_at_prediction']:
            reasons.append('observation_count_mismatch')
        if reasons:
            hits.append({'step': record['step'], 'trial_id': trial_id, 'reasons': reasons})
        events.extend((e['trial_id'], e['payload_sha256'])
                      for e in record['observations_after_prediction'])
    return {'triggered': coverage or bool(hits), 'prediction_sequence_mismatch': coverage,
            'trial_hits': hits}


def main():
    out = Path(__file__).resolve().parent / 'out'
    result = {}
    for path in sorted(out.rglob('metrics.json')):
        rows = json.loads(path.read_bytes())['per_run']
        directory = path.parent
        verdict_mismatches = []
        detail_mismatches = []
        for row in rows:
            manifest = json.loads((directory / row['input_manifest']).read_bytes())['trials']
            contract = json.loads((directory / row['contract_file']).read_bytes())
            records = [json.loads(line) for line in
                       (directory / row['records']).read_text().splitlines()]
            got = replay(records, manifest, contract)
            reference = row['r5']
            if got['triggered'] != reference['triggered']:
                verdict_mismatches.append(row['records'])
            if got != reference:
                detail_mismatches.append(row['records'])
        result[str(directory.relative_to(out))] = {
            'runs': len(rows), 'verdict_mismatch_count': len(verdict_mismatches),
            'detail_mismatch_count': len(detail_mismatches),
            'verdict_mismatches': verdict_mismatches, 'detail_mismatches': detail_mismatches,
        }
    print(json.dumps({
        'groups': result,
        'runs': sum(group['runs'] for group in result.values()),
        'verdict_mismatch_count': sum(group['verdict_mismatch_count'] for group in result.values()),
        'detail_mismatch_count': sum(group['detail_mismatch_count'] for group in result.values()),
    }, indent=2))


if __name__ == '__main__':
    main()
