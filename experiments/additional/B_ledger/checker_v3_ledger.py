"""R5 over committed observation events, prediction rows and input manifests."""

from typing import Any


def read_checks_r5(
    committed: list[dict[str, Any]],
    input_trials: list[dict[str, str]],
    contract: dict[str, str],
) -> dict[str, Any]:
    if contract['budget'] not in ('P1', 'D1'):
        raise ValueError('unsupported budget')
    if contract['reset_rule'] not in ('clear', 'continuous'):
        raise ValueError('unsupported reset rule')

    # 按可信输入顺序标出每次预测应当使用的观测范围。
    expected = {}
    expected_events = []
    start = 0
    for position, trial in enumerate(input_trials):
        if (contract['reset_rule'] == 'clear' and position
                and trial['session'] != input_trials[position - 1]['session']):
            start = position
        end = position + int(contract['budget'] == 'D1')
        expected[trial['trial_id']] = (trial, start, end)
        expected_events.append({
            'trial_id': trial['trial_id'], 'payload_sha256': trial['input_sha256']
        })

    ledger: list[dict[str, str]] = []
    trial_hits = []
    predicted_ids = []
    for row in committed:
        trial_id = row['trial_id']
        predicted_ids.append(trial_id)
        if row['ledger_cleared_before_prediction']:
            ledger.clear()
        ledger.extend(row['observations_before_prediction'])
        reasons = []
        match = expected.get(trial_id)
        if match is None:
            reasons.append('unknown_prediction_trial')
        else:
            trial, start, end = match
            if (row['session'], row['input_sha256']) != (trial['session'], trial['input_sha256']):
                reasons.append('prediction_input_mismatch')
            if ledger != expected_events[start:end]:
                reasons.append('observation_sequence_mismatch')
        if row['observed_count_at_prediction'] != len(ledger):
            reasons.append('observation_count_mismatch')
        if reasons:
            trial_hits.append({'step': row['step'], 'trial_id': trial_id, 'reasons': reasons})
        ledger.extend(row['observations_after_prediction'])

    coverage_mismatch = predicted_ids != [trial['trial_id'] for trial in input_trials]
    return {
        'triggered': bool(trial_hits) or coverage_mismatch,
        'prediction_sequence_mismatch': coverage_mismatch,
        'trial_hits': trial_hits,
    }
