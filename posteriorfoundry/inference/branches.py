"""计算条件证据下每个混合分支的责任概率。"""
from math import exp
from ..logmath import ZERO

def branch_probabilities(op, child_scores, parent_score):
    if parent_score == ZERO:
        return (0.0,) * len(op.children)
    return tuple(exp(w + child_scores[child] - parent_score)
                 for child, w in zip(op.children, op.log_weights))

