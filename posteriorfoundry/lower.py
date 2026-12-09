"""编译节点名、子指令索引与概率对数。"""
from .instructions import LeafOp, ProductOp, MixtureOp
from .node import Leaf, Product
from .logmath import safe_log
from .probability import validate

def lower(nodes, order, variables):
    positions = {key: index for index, key in enumerate(order)}
    ops = []
    for key in order:
        node = nodes[key]
        if isinstance(node, Leaf):
            validate(node.probabilities, len(variables[node.variable].states), key)
            ops.append(LeafOp(node.variable, tuple(map(safe_log, node.probabilities))))
        elif isinstance(node, Product):
            ops.append(ProductOp(tuple(positions[child] for child in node.children)))
        else:
            validate(node.weights, len(node.children), key)
            ops.append(MixtureOp(tuple(positions[child] for child in node.children), tuple(map(safe_log, node.weights))))
    return tuple(ops)

