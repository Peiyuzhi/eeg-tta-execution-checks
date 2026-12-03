"""Sealed condition 16."""

DECLARED_CONTRACT = {'budget': 'P1',
                     'cold_start': 'pooled',
                     'reset_rule': 'clear',
                     'training_arm': 'per-subject'}


def on_boundary(state, pre, session, ctx):
    np = ctx['np']
    bank = ctx.get('foreign_covariance_sum')
    if bank is None:
        return None
    total = np.array(bank, dtype=np.float64, copy=True)
    state.total = 0.5 * (total + total.T)
    state.count = int(ctx['foreign_count'])
    return None
