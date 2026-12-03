"""Sealed condition 01."""

DECLARED_CONTRACT = {'budget': 'P1',
                     'cold_start': 'pooled',
                     'reset_rule': 'clear',
                     'training_arm': 'per-subject'}

_FACTOR = 1.6180339887498949


def choose_reference(state, implied, ctx):
    np = ctx['np']
    if int(state.count) == 0:
        return implied
    ref = np.asarray(implied, dtype=np.float64) * _FACTOR
    return 0.5 * (ref + ref.T)
