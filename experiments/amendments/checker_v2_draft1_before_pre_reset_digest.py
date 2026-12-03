"""Checker v2: contract-relative execution checks over committed records only.

v1 (``e1_fault_injection.read_checks``) is imported unchanged and run side by side.
v2 reads the same committed records plus the two NEW digest fields and the declared
contract C. It never reads raw EEG, labels, or any fault identity.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path('/Users/peiyu_zhi/Desktop/论文/ICASSP（2）/方向4_跨被试MI免校准TTA')
sys.path.insert(0, str(ROOT / 'paper/scripts'))
import e1_fault_injection as original  # noqa: E402  (v1, frozen)

CHECKER_VERSION = 'checker_v2:2026-09-17'

# 声明合同：四个字段全部是公开输入，不含故障身份。
CONTRACT_FIELDS = ('budget', 'cold_start', 'reset_rule', 'training_arm')


def empty_state_digest() -> str:
    """Digest of the canonical post-reset state required by reset_rule='clear'."""
    return original.sha256_bytes(original.canonical_json_bytes(
        {'count': 0, 'total_sha256': None}))


def state_digest(count: int, total_digest: str | None) -> str:
    """Digest of the adapter state as observed at the operation point."""
    return original.sha256_bytes(original.canonical_json_bytes(
        {'count': int(count), 'total_sha256': total_digest}))


def read_checks_v2(committed: list[dict[str, Any]], contract: dict[str, str]) -> dict[str, Any]:
    """Apply R1', R2', R3 to committed records under the declared contract."""
    for field in CONTRACT_FIELDS:
        if field not in contract:
            raise ValueError(f'declared contract is missing {field}')
    expects_current = contract['budget'] == 'D1'

    # R1'：实际 applied reference 必须等于同一状态下合同蕴含的参考（不只与 pooled 比）。
    r1_hits = [r['trial_id'] for r in committed
               if r['applied_reference_sha256'] != r['contract_reference_sha256']]

    # R2'：会话边界比对「重置后状态摘要」与声明 reset_rule 要求的摘要，不比对计数。
    empty = empty_state_digest()
    r2_hits = []
    previous_state = None
    for r in committed:
        if r.get('reset_before_prediction'):
            observed = r.get('post_reset_state_digest')
            if observed is None:
                raise ValueError('boundary record without post_reset_state_digest')
            required = empty if contract['reset_rule'] == 'clear' else previous_state
            if required is not None and observed != required:
                r2_hits.append(r['trial_id'])
        previous_state = r['state_digest_at_prediction']

    # R3：规则体与 v1 逐字相同；v2 只把它的期望极性交给声明 budget，
    # 这样被声明的 current-trial 预算不会被判成故障。
    r3_hits = [r['trial_id'] for r in committed
               if 'observe' in r['event_order']
               and r['event_order'].index('observe') < r['event_order'].index('predict_recorded')]
    r3_fired = bool(r3_hits)
    r3_violation = r3_fired != expects_current

    r4 = original.det.detect_constant_prediction([r['prediction'] for r in committed])
    return {
        'checker_version': CHECKER_VERSION,
        'contract': {k: contract[k] for k in CONTRACT_FIELDS},
        "R1p_applied_reference_rule": {
            'triggered': bool(r1_hits), 'n_trials_off_contract_reference': len(r1_hits),
            'n_trials': len(committed)},
        "R2p_reset_state_digest": {
            'triggered': bool(r2_hits), 'n_boundaries_off_declared_state': len(r2_hits),
            'n_boundaries': sum(1 for r in committed if r.get('reset_before_prediction'))},
        'R3_order_contract': {
            'triggered': r3_fired, 'n_trials_observe_before_predict': len(r3_hits),
            'declared_expects_current_trial': expects_current, 'violation': r3_violation},
        'R4_output_health': {
            'triggered': bool(r4.triggered), 'modal_fraction': float(r4.statistic),
            'n_distinct_predicted_classes': r4.detail['n_distinct_classes']},
        'pattern': [bool(r1_hits), bool(r2_hits), r3_violation],
        'adjudication': 'EXECUTION_FAULT' if (r1_hits or r2_hits or r3_violation) else 'CLEAN',
    }


def read_checks_v1(committed: list[dict[str, Any]], pooled_digest: str) -> dict[str, Any]:
    """Run the frozen v1 checker on the same records, unchanged."""
    return original.read_checks(committed, pooled_digest)
