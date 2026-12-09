"""捕获拥有独立参数生命期的电路定义。"""
from dataclasses import dataclass
from typing import Mapping
from types import MappingProxyType
from .domain import Variable
from .node import Leaf, Product, Mixture

@dataclass(frozen=True)
class Definition:
    variables: tuple[Variable, ...]
    nodes: Mapping[str, Leaf | Product | Mixture]
    root: str

    def __post_init__(self):
        object.__setattr__(self, 'variables', tuple(self.variables))
        object.__setattr__(self, 'nodes', MappingProxyType(dict(self.nodes)))

