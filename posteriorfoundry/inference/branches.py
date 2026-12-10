"""计算条件证据下每个混合分支的责任概率。"""
from ..logmath import ZERO, accurate_exp

def branch_probabilities(op, child_scores, parent_score):
    if parent_score == ZERO:
        return (0.0,) * len(op.children)
    return tuple(accurate_exp(w + child_scores[child] - parent_score)
                 for child, w in zip(op.children, op.log_weights))
