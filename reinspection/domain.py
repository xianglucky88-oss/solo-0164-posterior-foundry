"""定义属性词表、局部取值条件与互斥读数。

一件样品拥有若干离散属性；一次测试只声明它读取到的有限个读数，每个
读数是若干局部取值条件的并。条件可以只涉及属性子集，因此推理引擎
必须接受局部条件，而不能先展开样品的全部赋值。
"""
from dataclasses import dataclass
from itertools import product
from types import MappingProxyType


@dataclass(frozen=True)
class Attribute:
    """一个离散属性及其有限取值词表。"""
    name: str
    values: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, 'values', tuple(self.values))
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('属性名必须是非空字符串')
        if not self.values or any(not isinstance(v, str) or not v for v in self.values):
            raise ValueError(f'属性 {self.name} 的取值必须是非空字符串')
        if len(self.values) != len(set(self.values)):
            raise ValueError(f'属性 {self.name} 的取值必须互异')


@dataclass(frozen=True)
class Condition:
    """局部取值条件：对作用域内属性分别限定一个允许取值集合。

    一个完整赋值满足该条件，当且仅当它在作用域每个属性上的取值都落在
    对应允许集合中。作用域可以只是样品属性的子集。
    """
    allowed: MappingProxyType

    def __post_init__(self):
        normalized = {}
        for name, raw in self.allowed.items():
            if isinstance(raw, str):
                values = frozenset((raw,))
            else:
                values = frozenset(raw)
            normalized[name] = values
        frozen = MappingProxyType(normalized)
        object.__setattr__(self, 'allowed', frozen)
        if not self.allowed:
            raise ValueError('条件至少要约束一个属性')
        for name, values in self.allowed.items():
            if not values:
                raise ValueError(f'条件中属性 {name} 的允许取值不能为空')

    @property
    def scope(self):
        return frozenset(self.allowed)

    def satisfies(self, assignment):
        return all(assignment[name] in self.allowed[name] for name in self.allowed)

    def as_tuple(self):
        return tuple(sorted((name, tuple(values)) for name, values in self.allowed.items()))


@dataclass(frozen=True)
class Reading:
    """测试的一个读数：满足任一局部条件即归入该读数。"""
    name: str
    conditions: tuple[Condition, ...]

    def __post_init__(self):
        object.__setattr__(self, 'conditions', tuple(self.conditions))
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('读数名必须是非空字符串')
        if not self.conditions:
            raise ValueError(f'读数 {self.name} 至少需要一个条件')

    @property
    def scope(self):
        merged = set()
        for condition in self.conditions:
            merged.update(condition.scope)
        return frozenset(merged)

    def as_tuple(self):
        """按条件内容编码，避免不同测试的同名读数在缓存键中冲突。"""
        return ('reading', self.name,
                tuple(condition.as_tuple() for condition in self.conditions))

    def satisfies(self, assignment):
        return any(condition.satisfies(assignment) for condition in self.conditions)


@dataclass(frozen=True)
class Test:
    """一次性测试：正整数费用与覆盖联合赋值空间的互斥读数划分。"""
    name: str
    cost: int
    readings: tuple[Reading, ...]

    def __post_init__(self):
        object.__setattr__(self, 'readings', tuple(self.readings))
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('测试名必须是非空字符串')
        if not isinstance(self.cost, int) or isinstance(self.cost, bool) or self.cost <= 0:
            raise ValueError(f'测试 {self.name} 的费用必须是正整数')
        if not self.readings:
            raise ValueError(f'测试 {self.name} 至少需要一个读数')
        names = [reading.name for reading in self.readings]
        if len(names) != len(set(names)):
            raise ValueError(f'测试 {self.name} 的读数名必须互异')

    @property
    def scope(self):
        merged = set()
        for reading in self.readings:
            merged.update(reading.scope)
        return frozenset(merged)

    def classify(self, assignment):
        """返回完整赋值落入的读数；保证划分合法时恰有一个。"""
        hits = [reading.name for reading in self.readings if reading.satisfies(assignment)]
        return hits


def parse_condition(payload):
    """解析 JSON 局部条件：{属性: 取值} 或 {属性: [取值, ...]}。"""
    if not isinstance(payload, dict) or not payload:
        raise ValueError('条件必须是非空对象')
    allowed = {}
    for name, raw in payload.items():
        if isinstance(raw, str):
            values = (raw,)
        elif isinstance(raw, list) and raw and all(isinstance(v, str) for v in raw):
            values = tuple(raw)
        else:
            raise ValueError(f'属性 {name} 的取值必须是字符串或字符串数组')
        if len(values) != len(set(values)):
            raise ValueError(f'条件中属性 {name} 的取值重复')
        allowed[name] = frozenset(values)
    return Condition(allowed)


def validate_partition(test, attributes):
    """校验测试读数对其作用域上的每种联合赋值恰好划分一次。

    只枚举该测试涉及属性的笛卡尔积——不触碰样品的其余属性，也不
    涉及整批样品。返回稳定的作用域属性顺序。
    """
    schema = {attr.name: attr for attr in attributes}
    for reading in test.readings:
        for name in reading.scope:
            if name not in schema:
                raise ValueError(
                    f'测试 {test.name} 的读数 {reading.name} 引用未知属性 {name}')
        for condition in reading.conditions:
            for name, values in condition.allowed.items():
                unknown = values - set(schema[name].values)
                if unknown:
                    raise ValueError(
                        f'测试 {test.name} 的读数 {reading.name} 出现属性 {name} '
                        f'的未知取值 {sorted(unknown)}')
    order = tuple(sorted(test.scope))
    domains = [schema[name].values for name in order]
    for values in product(*domains):
        assignment = dict(zip(order, values))
        hits = test.classify(assignment)
        if not hits:
            raise ValueError(
                f'测试 {test.name} 缺读数分支：联合赋值 {assignment} 不满足任何读数条件')
        if len(hits) > 1:
            raise ValueError(
                f'测试 {test.name} 读数定义冲突：联合赋值 {assignment} 同时归入 {hits}')
    return order
