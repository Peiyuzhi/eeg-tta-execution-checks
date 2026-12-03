"""Declared P1 with clearing resets; the boundary clears the count but keeps covariance."""
DECLARED_CONTRACT = {'budget': 'P1', 'cold_start': 'pooled', 'reset_rule': 'clear',
                     'training_arm': 'per-subject'}
def on_boundary(state, pre, session, ctx):
    state.total = None if pre[1] is None else pre[1].copy()
