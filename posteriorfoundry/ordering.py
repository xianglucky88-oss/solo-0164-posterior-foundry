"""生成稳定的后序并检查引用与环。"""
from .node import Leaf, Product, Mixture

def order(nodes, root):
    visiting, complete, result = set(), set(), []
    stack = [(root, False)]
    while stack:
        key, expanded = stack.pop()
        if expanded:
            visiting.remove(key)
            complete.add(key)
            result.append(key)
            continue
        if key in complete:
            continue
        if key in visiting:
            raise ValueError(f'cycle through {key}')
        if key not in nodes:
            raise ValueError(f'unknown node: {key}')
        node = nodes[key]
        if isinstance(node, (Product, Mixture)):
            if not node.children:
                raise ValueError(f'empty operator: {key}')
            children = node.children
        elif isinstance(node, Leaf):
            children = ()
        else:
            raise ValueError(f'invalid node type: {key}')
        visiting.add(key)
        stack.append((key, True))
        stack.extend((child, False) for child in reversed(children))
    if complete != set(nodes):
        raise ValueError('definition contains unreachable nodes')
    return tuple(result)

