"""校验输入概率表并归一化学习后的计数。"""
from math import fsum, isclose, isfinite

def validate(row, size, key):
    if len(row) != size or any(not isfinite(x) or x < 0 for x in row):
        raise ValueError(f'invalid probability row: {key}')
    if not isclose(fsum(row), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f'probabilities must sum to one: {key}')

def normalize(counts, old, pseudocount):
    adjusted = tuple(count + pseudocount for count in counts)
    total = fsum(adjusted)
    return tuple(count / total for count in adjusted) if total else old

