"""Sealed condition 04."""

DECLARED_CONTRACT = {'budget': 'D1',
                     'cold_start': 'pooled',
                     'reset_rule': 'clear',
                     'training_arm': 'per-subject'}


def observe_timing(index, ctx):
    return 'current'
