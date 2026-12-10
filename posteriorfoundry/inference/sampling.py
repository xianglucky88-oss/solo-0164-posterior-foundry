"""沿着与观测相容的分支采样完整状态。"""
from .branches import branch_probabilities
from .choice import choose
from .condition import condition
from ..instructions import LeafOp, ProductOp
from .leaf_states import posterior_states
from .scenarios import samples_without_replacement

__all__ = ('samples', 'samples_without_replacement')

def samples(program, evidence, count, rng):
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError('count must be a nonnegative integer')
    observed, scores = condition(program, evidence)
    for _ in range(count):
        assignment = {}
        stack = [len(program.operations) - 1]
        while stack:
            index = stack.pop()
            op = program.operations[index]
            if isinstance(op, LeafOp):
                selected = choose(posterior_states(op, observed), rng)
                assignment[op.variable] = program.variables[op.variable].states[selected]
            elif isinstance(op, ProductOp):
                stack.extend(reversed(op.children))
            else:
                selected = choose(branch_probabilities(op, scores, scores[index]), rng)
                stack.append(op.children[selected])
        yield assignment

