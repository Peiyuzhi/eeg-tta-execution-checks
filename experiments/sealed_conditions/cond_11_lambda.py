"""Sealed condition 11."""

DECLARED_CONTRACT = {'budget': 'P1',
                     'cold_start': 'pooled',
                     'reset_rule': 'clear',
                     'training_arm': 'per-subject'}

_HOLD = 3
_HELD = {'ref': None, 'at': -1}


def choose_reference(state, implied, ctx):
    np = ctx['np']
    count = int(state.count)
    held = _HELD['ref']
    fresh = np.asarray(implied, dtype=np.float64)
    stale = (held is not None
             and held.shape == fresh.shape
             and count >= _HELD['at']
             and count - _HELD['at'] < _HOLD)
    if stale:
        return held
    kept = np.array(fresh, dtype=np.float64, copy=True)
    _HELD['ref'] = kept
    _HELD['at'] = count
    return kept
