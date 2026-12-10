"""冻结权重的精确数值表示与边缘化视图构造。

距离计算采用有理数精确语义：所有叶概率与混合权重都从冻结的电路定义转为
``fractions.Fraction``，收缩过程中不引入浮点舍入，仅在最终返回时按调用方需要
转成浮点。证据在边缘化之前钉入叶节点，因此被边缘化的观测变量仍按其观测状态
贡献质量，而不是被无条件求和。
"""
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

from ..instructions import LeafOp, ProductOp
from ..logmath import ZERO


@dataclass(frozen=True)
class ExactProgram:
    """与编译计划一一对应的精确权重电路。

    ``nodes`` 按编译后序排列，下标与 ``program.order`` / ``program.operations`` 对齐。
    每个节点是不可变视图字典，种类取 ``leaf`` / ``prod`` / ``mix`` / ``const``。
    """
    variables: tuple[str, ...]
    sizes: dict[str, int]
    scopes: tuple[frozenset[str], ...]
    nodes: tuple[dict, ...]
    root: int


def build_exact(program):
    """从只读编译计划提取精确权重电路。"""
    variables = tuple(program.variables)
    sizes = {name: len(variable.states) for name, variable in program.variables.items()}
    logical = program.definition.nodes
    nodes = []
    scopes = []
    for index, key in enumerate(program.order):
        op = program.operations[index]
        scope = program.scopes[key]
        scopes.append(scope)
        source = logical[key]
        if isinstance(op, LeafOp):
            weights = _exact_normalized(source.probabilities, op.log_probabilities)
            nodes.append({'kind': 'leaf', 'scope': scope, 'variable': op.variable,
                          'weights': weights})
        elif isinstance(op, ProductOp):
            nodes.append({'kind': 'prod', 'scope': scope,
                          'children': tuple(op.children)})
        else:
            weights = _exact_normalized(source.weights, op.log_weights)
            nodes.append({'kind': 'mix', 'scope': scope,
                          'branches': tuple(zip(weights, op.children))})
    return ExactProgram(variables, sizes, tuple(scopes), tuple(nodes), len(nodes) - 1)


def _exact_normalized(values, log_values):
    """把冻结的浮点参数行转为精确有理数行。

    输入概率表在编译前已通过归一化校验，但二进制浮点无法精确表达 0.3 这类小数。
    这里先恢复每个非零参数的有理数，再按行归一化，使各行在精确语义下严格求和为
    一；编译产物中的 ``-inf`` 对数质量对应真正的零质量，必须原样保留为零，避免
    被浮点反演成极小的非零值。
    """
    exact = tuple(Fraction(0) if not isfinite(value) or log == ZERO else Fraction(value)
                  for value, log in zip(values, log_values))
    total = sum(exact, Fraction(0))
    if total == 0:
        raise ValueError('parameter row has zero total mass')
    return tuple(value / total for value in exact)


@dataclass(frozen=True)
class MarginalView:
    """原电路相对某个保留变量集的边缘化视图。"""
    nodes: dict
    root: int


def marginal_view(exact, keep, evidence):
    """构造保留 ``keep`` 变量、其余变量求和后的精确视图。

    ``evidence`` 为已编码的变量状态坐标映射。证据变量即使不在保留集中，也保留为
    仅观测状态非零的叶节点（而不是折叠为常数），以便多副本收缩时正确施加状态
    耦合；非观测变量被边缘化时折叠为质量总和常数。
    """
    keep = frozenset(keep)
    evidence = dict(evidence)
    out = []
    nodes = {}
    for index, node in enumerate(exact.nodes):
        scope = exact.scopes[index]
        kind = node['kind']
        if kind == 'leaf':
            variable = node['variable']
            weights = list(node['weights'])
            observed_state = evidence.get(variable)
            if observed_state is not None:
                # 证据钉入：非观测状态全部清零，观测状态保留原权重。
                weights = [weight if state == observed_state else Fraction(0)
                           for state, weight in enumerate(weights)]
            if variable not in keep and observed_state is None:
                identity = _new_node(nodes, {
                    'kind': 'const', 'scope': scope, 'value': sum(weights)})
                out.append(identity)
            else:
                identity = _new_node(nodes, {
                    'kind': 'leaf', 'scope': scope, 'variable': variable,
                    'weights': tuple(weights),
                    'pinned': observed_state})
                out.append(identity)
        elif kind == 'prod':
            children = tuple(out[child] for child in node['children'])
            if all(nodes[child]['kind'] == 'const' for child in children):
                value = Fraction(1)
                for child in children:
                    value *= nodes[child]['value']
                out.append(_new_node(nodes, {'kind': 'const', 'scope': scope, 'value': value}))
            else:
                out.append(_new_node(nodes, {'kind': 'prod', 'scope': scope,
                                             'children': children}))
        else:
            branches = tuple((weight, out[child]) for weight, child in node['branches'])
            if all(nodes[child]['kind'] == 'const' for _, child in branches):
                value = sum(weight * nodes[child]['value'] for weight, child in branches)
                out.append(_new_node(nodes, {'kind': 'const', 'scope': scope, 'value': value}))
            else:
                out.append(_new_node(nodes, {'kind': 'mix', 'scope': scope,
                                             'branches': branches}))
    return MarginalView(nodes, out[-1])


def _new_node(nodes, payload):
    identity = len(nodes)
    nodes[identity] = payload
    return identity
