"""Declared P1; prediction always applies the pooled source reference."""
DECLARED_CONTRACT = {'budget': 'P1', 'cold_start': 'pooled', 'reset_rule': 'clear',
                     'training_arm': 'per-subject'}
def choose_reference(state, implied, ctx):
    return ctx['pooled'].copy()
