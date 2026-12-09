"""在显式状态空间预算内搜索联合最可能赋值。"""
from itertools import product
from math import prod
from .condition import condition
from .likelihood import log_likelihood

def mode(program, evidence, budget=10000):
    condition(program, evidence)
    free = [var for name, var in program.variables.items() if name not in evidence]
    if prod(len(var.states) for var in free) > budget:
        raise ValueError('joint assignment budget exceeded')
    best, best_log = None, float('-inf')
    for values in product(*(var.states for var in free)):
        candidate = dict(evidence)
        candidate.update((var.name, value) for var, value in zip(free, values))
        score = log_likelihood(program, candidate)
        if score > best_log:
            best, best_log = candidate, score
    return best, best_log

