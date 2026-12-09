"""提供可以表示零概率的对数似然查询。"""
from math import fsum
from .evidence import encode
from .forward import forward

def log_likelihood(program, evidence):
    return forward(program, encode(program, evidence))[-1]


def mean_log_likelihood(program, records):
    """整批记录的逐样本平均对数似然（``fsum`` 求和后除以记录数）。"""
    records = tuple(records)
    if not records:
        raise ValueError('expected at least one training record')
    return fsum(log_likelihood(program, record) for record in records) / len(records)

