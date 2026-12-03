"""Sealed condition 03."""

DECLARED_CONTRACT = {'budget': 'P1',
                     'cold_start': 'pooled',
                     'reset_rule': 'clear',
                     'training_arm': 'per-subject'}


def on_boundary(state, pre, session, ctx):
    state.restore(pre)
    return None
