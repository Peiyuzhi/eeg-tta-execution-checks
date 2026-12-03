"""Sealed condition 14."""

DECLARED_CONTRACT = {'budget': 'P1',
                     'cold_start': 'pooled',
                     'reset_rule': 'clear',
                     'training_arm': 'per-subject'}

_MARKED = (12, 27, 41)


def stream_plan(n, ctx):
    return [i for i in range(n) if i not in _MARKED]
