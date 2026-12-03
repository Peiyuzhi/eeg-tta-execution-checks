"""Sealed condition 12."""

DECLARED_CONTRACT = {'budget': 'P1',
                     'cold_start': 'pooled',
                     'reset_rule': 'clear',
                     'training_arm': 'per-subject'}


def choose_reference(state, implied, ctx):
    np = ctx['np']
    ref = np.array(ctx['pooled'], dtype=np.float64, copy=True)
    return 0.5 * (ref + ref.T)
