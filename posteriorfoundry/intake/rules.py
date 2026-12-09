"""已发布的中心入库规则、样品身份与批声明。

一个中心规则列出若干不同属性（电路变量），每个属性带有各自的可接受状态
集合以及该属性需要命中的数量；整批规则要求命中属性总数至少达到
``required_matches``。未提供任何规则的中心没有筛选，视为总能通过。
"""
from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True)
class IntakeRule:
    """单条属性可接受值约束。

    ``variable`` 是电路变量名，``acceptable`` 是该变量可接受的状态名集合，
    ``needed`` 是本属性需要命中的可接受状态数量（取值 0 或 1）。
    """
    variable: str
    acceptable: frozenset[str]
    needed: int = 1

    def __post_init__(self):
        object.__setattr__(self, 'acceptable', frozenset(self.acceptable))
        if not isinstance(self.variable, str) or not self.variable:
            raise ValueError('rule variable must be a nonempty string')
        if not self.acceptable:
            raise ValueError(f'rule {self.variable!r} needs at least one acceptable state')
        if self.needed not in (0, 1):
            raise ValueError('rule needed count must be 0 or 1')
        if any(not isinstance(value, str) or not value for value in self.acceptable):
            raise ValueError('acceptable states must be nonempty strings')


@dataclass(frozen=True)
class QCCenter:
    """一个质检中心发布的入库规则。

    无筛选中心（``rules`` 为空）视为总能通过，其条件对数概率就是普通似然。
    """
    center_id: str
    version: str
    rules: tuple[IntakeRule, ...] = ()
    required_matches: int | None = None

    def __post_init__(self):
        object.__setattr__(self, 'rules', tuple(self.rules))
        if not isinstance(self.center_id, str) or not self.center_id:
            raise ValueError('center id must be a nonempty string')
        if not isinstance(self.version, str) or not self.version:
            raise ValueError('center rule version must be a nonempty string')
        variables = [rule.variable for rule in self.rules]
        if len(set(variables)) != len(variables):
            raise ValueError(f'center {self.center_id!r} lists duplicate rule attributes')
        if self.rules:
            required = len(self.rules) if self.required_matches is None else self.required_matches
            if not isinstance(required, int) or isinstance(required, bool):
                raise ValueError('required_matches must be an integer')
            if not 1 <= required <= len(self.rules):
                raise ValueError('required_matches must lie between 1 and the number of rules')
            object.__setattr__(self, 'required_matches', required)
        elif self.required_matches is not None:
            raise ValueError('a center without rules cannot require matches')

    @property
    def has_filter(self):
        return bool(self.rules)


@dataclass(frozen=True)
class SampleRecord:
    """样品身份与该样品的部分检测记录。

    未记录的筛选属性不会被赋值，评分时保留全部可能解释。原始检测记录只随
    样品声明存在，评分结果不回传记录内容。
    """
    sample_id: str
    observed: MappingProxyType = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, 'observed', MappingProxyType(dict(self.observed)))
        if not isinstance(self.sample_id, str) or not self.sample_id:
            raise ValueError('sample id must be a nonempty string')
        for name, state in self.observed.items():
            if not isinstance(name, str) or not name:
                raise ValueError('observed variable names must be nonempty strings')
            if not isinstance(state, str) or not state:
                raise ValueError('observed states must be nonempty strings')


@dataclass(frozen=True)
class BatchDeclaration:
    """同一逻辑批的样品身份与适用中心规则声明。

    规则版本与样品身份齐备（批 id、非空样品、中心版本完整）才可发布。
    """
    batch_id: str
    samples: tuple[SampleRecord, ...]
    centers: tuple[QCCenter, ...]
    gradient_node: str | None = None

    def __post_init__(self):
        object.__setattr__(self, 'samples', tuple(self.samples))
        object.__setattr__(self, 'centers', tuple(self.centers))
        if not isinstance(self.batch_id, str) or not self.batch_id:
            raise ValueError('batch id must be a nonempty string')
        if not self.samples:
            raise ValueError('a releasable batch needs at least one sample')
        sample_ids = [sample.sample_id for sample in self.samples]
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError('sample ids must be unique within a batch')
        if not self.centers:
            raise ValueError('a releasable batch needs at least one center rule')
        center_ids = [center.center_id for center in self.centers]
        if len(set(center_ids)) != len(center_ids):
            raise ValueError('center ids must be unique within a batch')
        if any(not center.version for center in self.centers):
            raise ValueError('every center must declare a rule version')

    def releasable(self):
        """发布闸门：身份与规则版本齐备。"""
        return (bool(self.batch_id) and bool(self.samples) and bool(self.centers)
                and all(center.version for center in self.centers))
