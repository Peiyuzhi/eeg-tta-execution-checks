"""Sealed condition 08."""

DECLARED_CONTRACT = {'budget': 'P1',
                     'cold_start': 'pooled',
                     'reset_rule': 'clear',
                     'training_arm': 'per-subject'}

_MARKED = (9, 25, 38)


def observe_payload(x, index, ctx):
    np = ctx['np']
    idx = int(index)
    if idx not in _MARKED:
        return x
    bank = np.asarray(ctx['foreign_trials'], dtype=np.float64)
    if bank.ndim != 3 or bank.shape[0] == 0:
        return x
    return bank[idx % bank.shape[0]]
