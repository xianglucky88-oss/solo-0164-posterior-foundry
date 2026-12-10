"""校验输入概率表并归一化学习后的计数。"""
from math import fsum, isclose, isfinite
from .logmath import safe_log, accurate_exp

def validate(row, size, key):
    if len(row) != size or any(not isfinite(x) or x < 0 for x in row):
        raise ValueError(f'invalid probability row: {key}')
    if not isclose(fsum(row), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f'probabilities must sum to one: {key}')

def normalize(counts, old, pseudocount):
    adjusted = tuple(count + pseudocount for count in counts)
    total = fsum(adjusted)
    if not total:
        return old
    result = tuple(count / total for count in adjusted)
    # 普通除法在次正规数边界会把本可表示的正值比值冲刷为零；仅在出现这种
    # “正计数却得到零”的情况时改在对数域重算，正规数输入保持逐位一致。
    if any(ratio == 0.0 and count > 0.0 for ratio, count in zip(result, adjusted)):
        log_total = safe_log(total)
        result = tuple(accurate_exp(safe_log(count) - log_total) for count in adjusted)
    return result
