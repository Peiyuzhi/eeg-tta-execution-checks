"""Declared P1; a non-cold-start prediction applies identity instead of the buffer."""
DECLARED_CONTRACT = {'budget': 'P1', 'cold_start': 'pooled', 'reset_rule': 'clear',
                     'training_arm': 'per-subject'}
def choose_reference(state, implied, ctx):
    return ctx['np'].eye(ctx['n_channels']) if state.count > 0 else implied
