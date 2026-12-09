"""迭代更新模型并记录每个版本的批量似然。"""
from math import fsum, isfinite
from ..inference.condition import condition
from .counts import add_counts, empty_counts
from ..inference.likelihood import log_likelihood
from .reestimate import reestimate

def fit(program, records, iterations=1, pseudocount=0.0):
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError('iterations must be a nonnegative integer')
    if not isfinite(pseudocount) or pseudocount < 0:
        raise ValueError('pseudocount must be finite and nonnegative')
    data = tuple(dict(record) for record in records)
    if not data:
        raise ValueError('expected at least one training record')
    history = [fsum(log_likelihood(program, record) for record in data)]
    for _ in range(iterations):
        totals = empty_counts(program)
        for record in data:
            observed, scores = condition(program, record)
            add_counts(program, observed, scores, totals)
        program = reestimate(program, totals, pseudocount)
        history.append(fsum(log_likelihood(program, record) for record in data))
    return program, tuple(history)

