"""两组属性在条件证据下的联合依赖距离。

对互不重叠的属性组 A、B，交付条件联合后验 ``q(a,b)`` 与两组条件边缘后验乘积
``r(a) s(b)`` 在 A、B 联合赋值空间上的平方欧氏距离

    D = sum_{a,b} ( q(a,b) - r(a) s(b) )^2

其中各组内的关联被完整保留，不能用单属性两两结果代替。实现上把距离改写成四个
无需展开联合表的电路收缩量，沿调用方提供的二叉属性树做多项式时间动态规划，
并以冻结权重的精确有理数语义计算，最终按需转成浮点。
"""
from dataclasses import dataclass
from fractions import Fraction

from .evidence import encode
from .exact import build_exact, marginal_view
from .contraction import contract
from ..vtree import VTree, validate_contract


@dataclass(frozen=True)
class DependencyDistance:
    """一次成功的联合依赖查询结果。"""
    group_a: tuple[str, ...]
    group_b: tuple[str, ...]
    distance: float
    exact_distance: Fraction
    log_evidence: float


class ZeroMassEvidenceError(ValueError):
    """零质量证据不能条件化，与既有 condition 语义保持一致。"""


def dependency_distance(program, tree, group_a, group_b, evidence):
    """计算单个样品单条证据下的联合依赖距离。

    ``tree`` 为满足 :func:`posteriorfoundry.vtree.validate_contract` 的二叉属性树；
    ``group_a``、``group_b`` 为两个互不重叠的变量名序列。证据为状态名到状态值的
    部分观测映射，与库内其他查询使用同一编码规则。
    """
    _check_tree(tree, program)
    group_a, group_b = _check_groups(program, group_a, group_b)
    encoded = encode(program, evidence)
    exact = build_exact(program)

    full = marginal_view(exact, exact.variables, encoded)
    evidence_mass = contract((full,), (full.root,), tree, frozenset(), exact.sizes)
    if evidence_mass == 0:
        raise ZeroMassEvidenceError('conditioning evidence has zero probability')

    keep_ab = frozenset(group_a) | frozenset(group_b)
    view_ab = marginal_view(exact, keep_ab, encoded)
    view_a = marginal_view(exact, frozenset(group_a), encoded)
    view_b = marginal_view(exact, frozenset(group_b), encoded)
    view_none = marginal_view(exact, frozenset(), encoded)

    s_ab = contract((view_ab, view_ab), (view_ab.root, view_ab.root),
                    tree, keep_ab, exact.sizes)
    s_a = contract((view_a, view_a), (view_a.root, view_a.root),
                   tree, frozenset(group_a), exact.sizes)
    s_b = contract((view_b, view_b), (view_b.root, view_b.root),
                   tree, frozenset(group_b), exact.sizes)
    normalizer = contract((view_none,), (view_none.root,),
                          tree, frozenset(), exact.sizes)
    trilinear = contract((view_ab, view_a, view_b),
                         (view_ab.root, view_a.root, view_b.root),
                         tree, keep_ab, exact.sizes)

    z2 = normalizer * normalizer
    exact_distance = (s_ab / z2
                      - 2 * trilinear / (z2 * normalizer)
                      + s_a * s_b / (normalizer ** 4))
    # 距离是平方和，精确计算可能只在分子层面出现可抵消的负值；钳制到零。
    if exact_distance < 0:
        exact_distance = Fraction(0)
    return DependencyDistance(
        tuple(group_a), tuple(group_b), float(exact_distance), exact_distance,
        _log_fraction(evidence_mass))


def _log_fraction(value: Fraction) -> float:
    from math import log
    return log(value.numerator) - log(value.denominator)


def _check_tree(tree, program):
    if not isinstance(tree, VTree):
        raise ValueError('tree must be a posteriorfoundry.vtree.VTree')
    violations = validate_contract(program, tree)
    if violations:
        first = violations[0]
        raise ValueError(
            f'product node {first.node!r} violates vtree contract: {first.reason}')


def _check_groups(program, group_a, group_b):
    a = tuple(group_a)
    b = tuple(group_b)
    if not a or not b:
        raise ValueError('both attribute groups must be nonempty')
    known = frozenset(program.variables)
    unknown = [name for name in (*a, *b) if name not in known]
    if unknown:
        raise ValueError(f'unknown group variable: {unknown[0]}')
    if len(set(a)) != len(a) or len(set(b)) != len(b):
        raise ValueError('variables cannot repeat within a group')
    if frozenset(a) & frozenset(b):
        raise ValueError('the two attribute groups must be disjoint')
    return a, b
