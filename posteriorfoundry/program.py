"""保存一次编译得到的只读执行计划。"""
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping
from .definition import Definition
from .domain import Variable
from .instructions import LeafOp, ProductOp, MixtureOp

@dataclass(frozen=True)
class Program:
    definition: Definition
    variables: Mapping[str, Variable]
    order: tuple[str, ...]
    scopes: Mapping[str, frozenset[str]]
    operations: tuple[LeafOp | ProductOp | MixtureOp, ...]

    def __getstate__(self):
        # MappingProxyType 不可直接 pickle，转回普通映射后再序列化。
        return {
            'definition': self.definition,
            'variables': dict(self.variables),
            'order': self.order,
            'scopes': dict(self.scopes),
            'operations': self.operations,
        }

    def __setstate__(self, state):
        object.__setattr__(self, 'definition', state['definition'])
        object.__setattr__(self, 'variables', MappingProxyType(state['variables']))
        object.__setattr__(self, 'order', state['order'])
        object.__setattr__(self, 'scopes', MappingProxyType(state['scopes']))
        object.__setattr__(self, 'operations', state['operations'])
