"""Declared D1: admitting the current trial before prediction is the declared budget."""
DECLARED_CONTRACT = {'budget': 'D1', 'cold_start': 'pooled', 'reset_rule': 'clear',
                     'training_arm': 'per-subject'}
def observe_timing(index, ctx):
    return 'current'
