"""以前向指令流计算每个子电路的证据似然。"""
from ..instructions import LeafOp, ProductOp
from ..logmath import logsumexp

def forward(program, observed):
    scores = []
    for op in program.operations:
        if isinstance(op, LeafOp):
            state = observed.get(op.variable)
            value = logsumexp(op.log_probabilities) if state is None else op.log_probabilities[state]
        elif isinstance(op, ProductOp):
            value = sum(scores[child] for child in op.children)
        else:
            value = logsumexp(weight + scores[child] for child, weight in zip(op.children, op.log_weights))
        scores.append(value)
    return tuple(scores)

