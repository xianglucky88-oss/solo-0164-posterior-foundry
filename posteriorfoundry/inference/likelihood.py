"""提供可以表示零概率的对数似然查询。"""
from .evidence import encode
from .forward import forward

def log_likelihood(program, evidence):
    return forward(program, encode(program, evidence))[-1]

