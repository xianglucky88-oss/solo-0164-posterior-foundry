"""复检方案的有限有向无环图。

测试节点声明针对哪件样品执行哪个测试，并按读数选择下一节点；叶节点
是方案的正常终止点。图在编译时检查未知引用、环与不可达节点。
"""
from dataclasses import dataclass
from types import MappingProxyType

from .errors import SchemeError


@dataclass(frozen=True)
class TestNode:
    """测试节点：对指定样品执行测试，按读数跳转。"""
    node_id: str
    sample_id: str
    test_name: str
    branches: MappingProxyType

    def __post_init__(self):
        object.__setattr__(self, 'branches', MappingProxyType(dict(self.branches)))
        if not isinstance(self.node_id, str) or not self.node_id:
            raise SchemeError('节点标识必须是非空字符串')
        if not self.branches:
            raise SchemeError(f'节点 {self.node_id} 没有任何读数分支',
                              {'node': self.node_id})


@dataclass(frozen=True)
class LeafNode:
    """方案叶：正常终止。"""
    node_id: str

    def __post_init__(self):
        if not isinstance(self.node_id, str) or not self.node_id:
            raise SchemeError('叶节点标识必须是非空字符串')


@dataclass(frozen=True)
class Scheme:
    """完整方案：节点表与入口节点。"""
    nodes: MappingProxyType
    root: str

    def __post_init__(self):
        object.__setattr__(self, 'nodes', MappingProxyType(dict(self.nodes)))
        if self.root not in self.nodes:
            raise SchemeError(f'入口节点 {self.root} 不存在', {'node': self.root})


def validate_dag(scheme):
    """检查节点引用、自环与有向环，并保证所有节点均从入口可达。"""
    nodes = scheme.nodes

    def successors(node):
        if isinstance(node, LeafNode):
            return ()
        return tuple(node.branches.values())

    for node_id, node in nodes.items():
        if isinstance(node, TestNode):
            for reading, target in node.branches.items():
                if target not in nodes:
                    raise SchemeError(
                        f'节点 {node_id} 的读数 {reading} 指向未知节点 {target}',
                        {'node': node_id, 'reading': reading, 'target': target})
                if target == node_id:
                    raise SchemeError(f'节点 {node_id} 存在自环', {'node': node_id})
    white, gray, black = set(), set(), set()
    stack = [(scheme.root, iter(successors(nodes[scheme.root])))]
    white.add(scheme.root)
    while stack:
        node_id, iterator = stack[-1]
        advanced = False
        for child in iterator:
            if child in black:
                continue
            if child in gray:
                raise SchemeError(f'方案存在有向环，经过节点 {child}',
                                  {'node': child})
            white.add(child)
            gray.add(child)
            stack.append((child, iter(successors(nodes[child]))))
            advanced = True
            break
        if not advanced:
            gray.discard(node_id)
            black.add(node_id)
            stack.pop()
    unreachable = set(nodes) - black
    if unreachable:
        raise SchemeError(f'方案存在不可达节点 {sorted(unreachable)}',
                          {'nodes': sorted(unreachable)})
    return tuple(black)
