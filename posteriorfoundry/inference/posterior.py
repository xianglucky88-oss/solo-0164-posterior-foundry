"""收集变量的后验边缘分布。"""
from .condition import condition
from .flow import reverse
from ..instructions import LeafOp
from .leaf_states import posterior_states
from ..logmath import accurate_multiply, accurate_sum

def marginals(program, evidence):
    observed, scores = condition(program, evidence)
    visits, _ = reverse(program, scores)
    totals = {name: [0.0] * len(variable.states) for name, variable in program.variables.items()}
    for op, mass in zip(program.operations, visits):
        if isinstance(op, LeafOp) and mass:
            for i, probability in enumerate(posterior_states(op, observed)):
                contribution = accurate_multiply(mass, probability)
                totals[op.variable][i] = accurate_sum((totals[op.variable][i], contribution))
    return {name: dict(zip(program.variables[name].states, counts)) for name, counts in totals.items()}
