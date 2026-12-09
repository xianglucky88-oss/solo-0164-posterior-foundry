"""暴露编译布局与共享节点的父引用数。"""
from collections import Counter
from .instructions import LeafOp

def describe(program):
    incoming = Counter(child for op in program.operations if not isinstance(op, LeafOp) for child in op.children)
    return tuple((key, tuple(sorted(program.scopes[key])), incoming[i]) for i, key in enumerate(program.order))

