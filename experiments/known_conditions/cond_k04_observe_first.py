"""Declared P1; the current trial is observed before the prediction is committed."""
DECLARED_CONTRACT = {'budget': 'P1', 'cold_start': 'pooled', 'reset_rule': 'clear',
                     'training_arm': 'per-subject'}
def observe_timing(index, ctx):
    return 'current'
