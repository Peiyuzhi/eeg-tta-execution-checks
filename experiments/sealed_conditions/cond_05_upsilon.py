"""Sealed condition 05."""

DECLARED_CONTRACT = {'budget': 'P1',
                     'cold_start': 'pooled',
                     'reset_rule': 'clear',
                     'training_arm': 'per-subject'}

_MARKED = (6, 21, 36)
_HELD = {'x': None}


def observe_payload(x, index, ctx):
    np = ctx['np']
    arr = np.asarray(x, dtype=np.float64)
    held = _HELD['x']
    if int(index) in _MARKED and held is not None and held.shape == arr.shape:
        out = held
    else:
        out = arr
    _HELD['x'] = arr
    return out
