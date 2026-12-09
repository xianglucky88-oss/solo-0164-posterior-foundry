"""处理零质量及极小非零质量的对数运算。"""
from math import exp, fsum, log, inf

ZERO = -inf

def safe_log(value):
    return log(value) if value else ZERO

def logsumexp(values):
    values = tuple(values)
    largest = max(values, default=ZERO)
    if largest == ZERO:
        return ZERO
    return largest + log(fsum(exp(x - largest) for x in values))

