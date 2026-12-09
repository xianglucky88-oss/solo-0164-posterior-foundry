"""收集变量的后验边缘分布。"""
from .condition import condition
from .flow import reverse
from ..instructions import LeafOp
from .leaf_states import posterior_states

def marginals(program, evidence):
    observed, scores = condition(program, evidence)
    visits, _ = reverse(program, scores)
    totals = {name: [0.0] * len(variable.states) for name, variable in program.variables.items()}
    for op, mass in zip(program.operations, visits):
        if isinstance(op, LeafOp) and mass:
            for i, probability in enumerate(posterior_states(op, observed)):
                totals[op.variable][i] += mass * probability
    return {name: dict(zip(program.variables[name].states, counts)) for name, counts in totals.items()}

