"""拒绝零质量条件并保留一次完整的前向结果。"""
from .evidence import encode
from .forward import forward
from ..logmath import ZERO
from .trace import Trace

def condition(program, observed):
    encoded = encode(program, observed)
    scores = forward(program, encoded)
    if scores[-1] == ZERO:
        raise ValueError('conditioning evidence has zero probability')
    return Trace(encoded, scores)

