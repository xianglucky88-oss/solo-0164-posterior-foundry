"""二叉属性树及乘积节点的树契约校验。

调用方给出一棵二叉属性树：每个变量恰为一个叶节点，每个内部节点拥有左右两棵
子树。合法电路中的每个乘积节点都必须在某个树节点处分解——乘积作用域等于该树
节点的叶集，且两个子电路的作用域分别等于左右子树的叶集（左右次序可交换）。
混合节点仍沿用电路既有的同作用域规则，不在本模块的强制范围内。
"""
from dataclasses import dataclass
from .node import Product


@dataclass(frozen=True)
class VTree:
    """二叉属性树节点。

    ``variable`` 为 None 时是内部节点，``left`` 与 ``right`` 均非空；否则是叶节点。
    ``scope`` 为该子树覆盖的全部变量名，构造时计算并冻结。
    """
    scope: frozenset[str]
    left: 'VTree | None' = None
    right: 'VTree | None' = None
    variable: 'str | None' = None

    def __post_init__(self):
        if self.variable is not None:
            if self.left is not None or self.right is not None:
                raise ValueError('vtree leaf cannot carry children')
            object.__setattr__(self, 'scope', frozenset((self.variable,)))
            return
        if self.left is None or self.right is None:
            raise ValueError('vtree internal node needs both children')
        if self.left.scope & self.right.scope:
            raise ValueError('vtree child scopes overlap')
        merged = self.left.scope | self.right.scope
        object.__setattr__(self, 'scope', frozenset(merged))

    @property
    def is_leaf(self):
        return self.variable is not None


def build_vtree(variables, structure):
    """从嵌套元组构造属性树。

    叶节点用变量名字符串表示；内部节点用二元组 ``(left, right)`` 表示，例如
    ``('x', ('y', 'z'))``。``variables`` 为电路声明的全部变量，树必须恰好覆盖
    每个变量一次，不多不少。
    """
    declared = tuple(variable.name for variable in variables)
    if len(set(declared)) != len(declared):
        raise ValueError('duplicate variable names in declaration')

    def build(node):
        if isinstance(node, str):
            if node not in declared:
                raise ValueError(f'vtree references unknown variable: {node}')
            return VTree(scope=frozenset((node,)), variable=node)
        if not isinstance(node, (tuple, list)) or len(node) != 2:
            raise ValueError('vtree internal node must be a two-element pair')
        return VTree(scope=frozenset(), left=build(node[0]), right=build(node[1]))

    tree = build(structure)
    seen = _collect_leaves(tree)
    if len(seen) != len(set(seen)):
        raise ValueError('vtree contains a repeated variable')
    covered = frozenset(seen)
    expected = frozenset(declared)
    if covered != expected:
        missing = sorted(expected - covered)
        extra = sorted(covered - expected)
        raise ValueError(f'vtree coverage mismatch, missing={missing}, extra={extra}')
    return tree


def _collect_leaves(tree):
    if tree.is_leaf:
        return [tree.variable]
    return _collect_leaves(tree.left) + _collect_leaves(tree.right)


@dataclass(frozen=True)
class ContractViolation:
    """单个乘积节点违反树契约的记录。"""
    node: str
    scope: frozenset[str]
    reason: str


def validate_contract(program, tree):
    """校验编译后电路的所有乘积节点是否满足属性树契约。

    返回全部违规记录；空元组表示电路合法。混合节点只按既有同作用域规则存在，
    不参与本检查。
    """
    if tree.scope != frozenset(program.variables):
        raise ValueError('vtree root must cover exactly the circuit variables')
    scope_by_node = {frozenset(scope): node for node, scope in program.scopes.items()}
    tree_nodes = _index_tree(tree)
    violations = []
    for key, node in program.definition.nodes.items():
        if not isinstance(node, Product):
            continue
        scope = program.scopes[key]
        owner = tree_nodes.get(scope)
        if owner is None:
            violations.append(ContractViolation(
                key, scope, 'product scope is not the leaf set of any vtree node'))
            continue
        child_scopes = tuple(program.scopes[child] for child in node.children)
        if len(child_scopes) != 2:
            violations.append(ContractViolation(
                key, scope,
                f'product needs exactly two children aligned to the vtree split, got {len(child_scopes)}'))
            continue
        ordered = (owner.left.scope, owner.right.scope)
        if tuple(child_scopes) not in (ordered, (ordered[1], ordered[0])):
            violations.append(ContractViolation(
                key, scope,
                'child circuit scopes do not match the left and right vtree subtrees'))
    return tuple(violations)


def _index_tree(tree):
    nodes = {tree.scope: tree}
    if not tree.is_leaf:
        nodes.update(_index_tree(tree.left))
        nodes.update(_index_tree(tree.right))
    return nodes
