"""Sealed condition 09."""

DECLARED_CONTRACT = {'budget': 'P1',
                     'cold_start': 'pooled',
                     'reset_rule': 'clear',
                     'training_arm': 'per-subject'}


def on_boundary(state, pre, session, ctx):
    np = ctx['np']
    prior_total = pre[1] if pre is not None and len(pre) > 1 else None
    if prior_total is not None:
        state.total = np.array(prior_total, dtype=np.float64, copy=True)
    state.count = 0
    return None
