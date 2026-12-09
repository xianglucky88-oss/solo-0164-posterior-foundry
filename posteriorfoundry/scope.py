"""验证乘积分解性、加权和的作用域一致性与根变量覆盖。"""
from .node import Leaf, Product

def scopes(nodes, order, variables):
    result = {}
    for key in order:
        node = nodes[key]
        if isinstance(node, Leaf):
            if node.variable not in variables:
                raise ValueError(f'unknown variable: {node.variable}')
            result[key] = frozenset((node.variable,))
        elif isinstance(node, Product):
            merged = set()
            for child in node.children:
                if merged & result[child]:
                    raise ValueError(f'product scopes overlap: {key}')
                merged.update(result[child])
            result[key] = frozenset(merged)
        else:
            first = result[node.children[0]]
            if any(result[child] != first for child in node.children):
                raise ValueError(f'mixture scopes differ: {key}')
            result[key] = first
    if result[order[-1]] != frozenset(variables):
        raise ValueError('root scope must cover all variables')
    return result

