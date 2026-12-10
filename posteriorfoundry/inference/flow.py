"""合并共享节点来自全部父路径的期望质量。"""
from .branches import branch_probabilities
from ..instructions import ProductOp, MixtureOp
from ..logmath import accurate_multiply, accurate_sum

def reverse(program, scores):
    visits = [0.0] * len(program.operations)
    visits[-1] = 1.0
    branches = {}
    for i in range(len(visits) - 1, -1, -1):
        op = program.operations[i]
        mass = visits[i]
        if isinstance(op, ProductOp):
            for child in op.children:
                visits[child] = accurate_sum((visits[child], mass))
        elif isinstance(op, MixtureOp):
            allocated = tuple(accurate_multiply(mass, share)
                              for share in branch_probabilities(op, scores, scores[i]))
            branches[i] = allocated
            for child, share in zip(op.children, allocated):
                visits[child] = accurate_sum((visits[child], share))
    return tuple(visits), branches
