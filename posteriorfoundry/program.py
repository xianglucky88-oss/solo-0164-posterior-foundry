"""保存一次编译得到的只读执行计划。"""
from dataclasses import dataclass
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

