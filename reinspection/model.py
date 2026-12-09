"""样品、初始证据与分类目标的声明模型。"""
from dataclasses import dataclass, field
from types import MappingProxyType

from .domain import Attribute, Condition, parse_condition
from .errors import SpecificationError
from .factor import Factor


@dataclass(frozen=True)
class Sample:
    """一件样品：属性词表、先验因子列表与初始证据条件的合取。"""
    sample_id: str
    attributes: tuple[Attribute, ...]
    priors: tuple[Factor, ...]
    evidence: tuple[Condition, ...]

    def __post_init__(self):
        object.__setattr__(self, 'attributes', tuple(self.attributes))
        object.__setattr__(self, 'priors', tuple(self.priors))
        object.__setattr__(self, 'evidence', tuple(self.evidence))
        if not isinstance(self.sample_id, str) or not self.sample_id:
            raise SpecificationError('样品标识必须是非空字符串')
        names = [attr.name for attr in self.attributes]
        if len(names) != len(set(names)):
            raise SpecificationError(f'样品 {self.sample_id} 的属性名重复',
                                     {'sample': self.sample_id})
        schema = {attr.name: attr for attr in self.attributes}
        domains = {name: attr.values for name, attr in schema.items()}
        for factor in self.priors:
            for name in factor.scope:
                if name not in schema:
                    raise SpecificationError(
                        f'样品 {self.sample_id} 的先验因子引用未知属性 {name}',
                        {'sample': self.sample_id, 'attribute': name})
            for key in factor.rows:
                for name, value in zip(factor.scope, key):
                    if value not in domains[name]:
                        raise SpecificationError(
                            f'样品 {self.sample_id} 的先验因子出现未知取值 {value}',
                            {'sample': self.sample_id, 'attribute': name, 'value': value})
        for condition in self.evidence:
            for name in condition.allowed:
                if name not in schema:
                    raise SpecificationError(
                        f'样品 {self.sample_id} 的初始证据引用未知属性 {name}',
                        {'sample': self.sample_id, 'attribute': name})

    @property
    def domains(self):
        return {attr.name: attr.values for attr in self.attributes}


@dataclass(frozen=True)
class Classifier:
    """调用方指定的分类目标与误判代价表。

    ``target`` 为属性名时直接以该属性取值为类别；也可以给出一组互斥
    读数式条件，把联合档位派生为类别。代价表给出真实类别到判定类别
    的代价，终止时取条件期望损失最小的判定。
    """
    target: str | tuple[str, ...]
    labels: tuple[str, ...]
    label_conditions: MappingProxyType | None
    costs: MappingProxyType

    def __post_init__(self):
        object.__setattr__(self, 'labels', tuple(self.labels))
        if not self.labels or len(self.labels) != len(set(self.labels)):
            raise SpecificationError('分类标签必须非空且互异')
        costs = {true: dict(row) for true, row in self.costs.items()}
        for true in self.labels:
            if true not in costs:
                raise SpecificationError(f'代价表缺少真实类别 {true} 的行')
            for predicted in self.labels:
                if predicted not in costs[true]:
                    raise SpecificationError(
                        f'代价表缺少 {true} -> {predicted} 的条目')
                value = costs[true][predicted]
                if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
                    raise SpecificationError(f'代价 {true} -> {predicted} 必须是非负数值')
            costs[true] = MappingProxyType(costs[true])
        object.__setattr__(self, 'costs', MappingProxyType(costs))
        if self.label_conditions is not None:
            object.__setattr__(self, 'label_conditions',
                               MappingProxyType(dict(self.label_conditions)))

    @property
    def is_attribute_target(self):
        return isinstance(self.target, str)

    def scope(self):
        if self.is_attribute_target:
            return frozenset((self.target,))
        merged = set()
        for conditions in self.label_conditions.values():
            for condition in conditions:
                merged.update(condition.scope)
        return frozenset(merged)


def validate_label_partition(sample, classifier):
    """校验派生分类标签在其作用域上互斥且穷尽（只枚举该局部作用域）。"""
    if classifier.is_attribute_target:
        return
    from itertools import product
    schema = {attr.name: attr for attr in sample.attributes}
    order = tuple(sorted(classifier.scope()))
    for values in product(*(schema[name].values for name in order)):
        assignment = dict(zip(order, values))
        matched = [label for label, conditions in classifier.label_conditions.items()
                   if any(condition.satisfies(assignment) for condition in conditions)]
        if not matched:
            raise SpecificationError(
                f'样品 {sample.sample_id} 的派生分类在赋值 {assignment} 上没有匹配标签',
                {'sample': sample.sample_id})
        if len(matched) > 1:
            raise SpecificationError(
                f'样品 {sample.sample_id} 的派生分类在赋值 {assignment} 上匹配多个标签 {matched}',
                {'sample': sample.sample_id})


def build_classifier(payload, sample):
    """解析单样品的分类目标声明。"""
    location = {'sample': sample.sample_id}
    if not isinstance(payload, dict):
        raise SpecificationError('分类目标必须是对象', location)
    schema = {attr.name: attr for attr in sample.attributes}
    label_conditions = None
    if 'attribute' in payload:
        target = payload['attribute']
        if target not in schema:
            raise SpecificationError(f'分类目标引用未知属性 {target}', location)
        labels = schema[target].values
    elif 'labels' in payload:
        labels_decl = payload['labels']
        if not isinstance(labels_decl, list) or not labels_decl:
            raise SpecificationError('派生分类标签必须是非空数组', location)
        labels = tuple(labels_decl)
        if len(labels) != len(set(labels)):
            raise SpecificationError('派生分类标签必须互异', location)
        raw_conditions = payload.get('conditions')
        if not isinstance(raw_conditions, dict) or set(raw_conditions) != set(labels):
            raise SpecificationError('每个派生标签必须恰好给出一组条件', location)
        label_conditions = {}
        for label in labels:
            parsed = []
            for raw in raw_conditions[label]:
                condition = parse_condition(raw)
                for name in condition.allowed:
                    if name not in schema:
                        raise SpecificationError(
                            f'标签 {label} 的条件引用未知属性 {name}', location)
                parsed.append(condition)
            label_conditions[label] = tuple(parsed)
        target = tuple(labels)
    else:
        raise SpecificationError('分类目标需要 attribute 或 labels 声明', location)
    cost_payload = payload.get('costs', {})
    if not isinstance(cost_payload, dict):
        raise SpecificationError('代价表必须是对象', location)
    costs = {}
    for true in labels:
        row = cost_payload.get(true)
        if not isinstance(row, dict):
            raise SpecificationError(f'代价表缺少真实类别 {true} 的行', location)
        costs[true] = {}
        for predicted in labels:
            if predicted not in row:
                raise SpecificationError(
                    f'代价表缺少 {true} -> {predicted} 的条目', location)
            value = row[predicted]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise SpecificationError(
                    f'代价 {true} -> {predicted} 必须是非负数值', location)
            costs[true][predicted] = value
    return Classifier(target, labels, label_conditions, costs)
