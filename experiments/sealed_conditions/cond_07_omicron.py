"""Sealed condition 07."""

DECLARED_CONTRACT = {'budget': 'P1',
                     'cold_start': 'pooled',
                     'reset_rule': 'clear',
                     'training_arm': 'per-subject'}


def stream_plan(n, ctx):
    return list(range(n))


def on_boundary(state, pre, session, ctx):
    return None


def choose_reference(state, implied, ctx):
    return implied


def observe_payload(x, index, ctx):
    return x


def observe_timing(index, ctx):
    return 'past'
