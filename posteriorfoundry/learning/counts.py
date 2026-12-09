"""存储并累加每条观测提供的叶和分支统计量。"""
from ..inference.flow import reverse
from ..instructions import LeafOp, MixtureOp
from ..inference.leaf_states import posterior_states

def empty_counts(program):
    totals = {}
    for i, op in enumerate(program.operations):
        if isinstance(op, LeafOp):
            totals[i] = [0.0] * len(op.log_probabilities)
        if isinstance(op, MixtureOp):
            totals[i] = [0.0] * len(op.children)
    return totals

def add_counts(program, observed, scores, totals):
    visits, branches = reverse(program, scores)
    for i, counts in totals.items():
        op = program.operations[i]
        if isinstance(op, LeafOp):
            weights = (value * visits[i] for value in posterior_states(op, observed))
        else:
            weights = branches[i]
        for j, value in enumerate(weights):
            counts[j] += value

