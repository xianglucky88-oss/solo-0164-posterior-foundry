"""以正质量候选执行概率抽样。"""
from math import fsum

def choose(weights, rng):
    target = rng.random() * fsum(weights)
    cumulative = 0.0
    last = None
    for index, weight in enumerate(weights):
        if weight <= 0:
            continue
        last = index
        cumulative += weight
        if target < cumulative:
            return index
    if last is None:
        raise ValueError('cannot sample a zero-mass row')
    return last

