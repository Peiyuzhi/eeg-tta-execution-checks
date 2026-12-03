"""Sealed condition 06."""

DECLARED_CONTRACT = {'budget': 'P1',
                     'cold_start': 'pooled',
                     'reset_rule': 'clear',
                     'training_arm': 'per-subject'}


def choose_reference(state, implied, ctx):
    np = ctx['np']
    if int(state.count) == 0:
        return implied
    return np.eye(int(ctx['n_channels']), dtype=np.float64)
