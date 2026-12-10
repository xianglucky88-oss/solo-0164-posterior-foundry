"""从叶参数及观测还原条件状态分布。"""
from ..logmath import logsumexp, accurate_exp

def posterior_states(op, observed):
    state = observed.get(op.variable)
    if state is not None:
        return tuple(float(i == state) for i in range(len(op.log_probabilities)))
    total = logsumexp(op.log_probabilities)
    return tuple(accurate_exp(value - total) for value in op.log_probabilities)
