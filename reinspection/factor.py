"""稀疏因子与变量消除。

因子只保存自己作用域上的非零权重行，因子之间的合并与求和都通过
变量消除完成：任何时刻都不需要枚举单件样品的全部属性赋值，更不会
展开整批样品的笛卡尔积。权重统一使用 :class:`fractions.Fraction`，
使重切样品、迁移节点后的结果与独立参考实现逐值相等。
"""
from fractions import Fraction
from itertools import product
from types import MappingProxyType


def as_weight(value):
    """把 JSON 中的数值或分数字符串转成精确非负有理数。"""
    if isinstance(value, bool):
        raise ValueError('权重不能是布尔值')
    if isinstance(value, int):
        weight = Fraction(value)
    elif isinstance(value, str):
        try:
            weight = Fraction(value)
        except (ValueError, ZeroDivisionError):
            raise ValueError(f'无法解析权重 {value!r}') from None
    elif isinstance(value, float):
        weight = Fraction(value)
    else:
        raise ValueError(f'不支持的权重类型：{type(value).__name__}')
    if weight < 0:
        raise ValueError('权重必须非负')
    return weight


class Factor:
    """作用域固定的稀疏因子；缺失行权重视为零。"""

    def __init__(self, scope, rows):
        self.scope = tuple(scope)
        index = {}
        for key, weight in rows:
            if len(key) != len(self.scope):
                raise ValueError('因子行的取值数与作用域不一致')
            key = tuple(key)
            if key in index:
                raise ValueError(f'因子作用域 {self.scope} 存在重复行 {key}')
            if weight != 0:
                index[key] = weight
        self.rows = MappingProxyType(index)

    @classmethod
    def uniform(cls, scope, domains, weight=Fraction(1)):
        rows = [(key, weight) for key in product(*(domains[name] for name in scope))]
        return cls(scope, rows)

    @classmethod
    def indicator(cls, condition, domains):
        """局部条件指示因子，只在条件作用域上建表。"""
        scope = tuple(sorted(condition.allowed))
        rows = []
        for key in product(*(domains[name] for name in scope)):
            assignment = dict(zip(scope, key))
            if condition.satisfies(assignment):
                rows.append((key, Fraction(1)))
        return cls(scope, rows)

    def get(self, assignment):
        key = tuple(assignment[name] for name in self.scope)
        return self.rows.get(key, Fraction(0))

    def total(self):
        return sum(self.rows.values(), Fraction(0))

    def normalized(self):
        total = self.total()
        if total == 0:
            raise ZeroDivisionError('零质量因子不能归一化')
        return Factor(self.scope, ((key, weight / total) for key, weight in self.rows.items()))


def multiply(left, right):
    """因子相乘；作用域不相交时直接做外积，相交时按公共属性对齐。"""
    common = tuple(name for name in left.scope if name in right.scope)
    scope = left.scope + tuple(name for name in right.scope if name not in common)
    right_index = {name: i for i, name in enumerate(right.scope)}
    rows = []
    for left_key, left_weight in left.rows.items():
        left_map = dict(zip(left.scope, left_key))
        for right_key, right_weight in right.rows.items():
            if all(left_map[name] == right_key[right_index[name]] for name in common):
                key = left_key + tuple(right_key[right_index[name]]
                                       for name in scope if name not in left.scope)
                rows.append((key, left_weight * right_weight))
    return Factor(scope, rows)


def sum_out(factor, names):
    """把给定属性边际化掉，剩余作用域保持原有顺序。"""
    names = frozenset(names)
    keep = tuple(name for name in factor.scope if name not in names)
    positions = [i for i, name in enumerate(factor.scope) if name in names]
    kept_positions = [i for i, name in enumerate(factor.scope) if name not in names]
    merged = {}
    for key, weight in factor.rows.items():
        new_key = tuple(key[i] for i in kept_positions)
        merged[new_key] = merged.get(new_key, Fraction(0)) + weight
    return Factor(keep, merged.items())


def variable_elimination(factors, query_scope, domains, order=None):
    """对因子列表做变量消除，返回查询作用域上的联合（未归一化）因子。"""
    if not factors:
        return Factor(tuple(sorted(query_scope)),
                      ((key, Fraction(1))
                       for key in product(*(domains[name] for name in sorted(query_scope)))))
    if order is None:
        queried = frozenset(query_scope)
        appeared = []
        for factor in factors:
            for name in factor.scope:
                if name not in appeared:
                    appeared.append(name)
        order = [name for name in appeared if name not in queried]
    workspace = list(factors)
    for name in order:
        involving = [factor for factor in workspace if name in factor.scope]
        if not involving:
            continue
        rest = [factor for factor in workspace if name not in factor.scope]
        product_factor = involving[0]
        for factor in involving[1:]:
            product_factor = multiply(product_factor, factor)
        workspace = rest + [sum_out(product_factor, (name,))]
    result = workspace[0]
    for factor in workspace[1:]:
        result = multiply(result, factor)
    wanted = tuple(query_scope)
    if frozenset(result.scope) != frozenset(wanted):
        raise RuntimeError('变量消除后的作用域与查询不一致')
    if result.scope != wanted:
        reorder = [result.scope.index(name) for name in wanted]
        rows = ((tuple(key[i] for i in reorder), weight) for key, weight in result.rows.items())
        result = Factor(wanted, rows)
    return result


def condition_indicator(conditions, domains):
    """把若干局部条件的合取编成指示因子列表。"""
    return [Factor.indicator(condition, domains) for condition in conditions]


def scope_of_conditions(conditions):
    merged = set()
    for condition in conditions:
        merged.update(condition.scope)
    return frozenset(merged)
