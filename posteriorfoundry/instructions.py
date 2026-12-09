"""承载已编码的叶与内部算子。"""
from dataclasses import dataclass

@dataclass(frozen=True)
class LeafOp:
    variable: str
    log_probabilities: tuple[float, ...]

@dataclass(frozen=True)
class ProductOp:
    children: tuple[int, ...]

@dataclass(frozen=True)
class MixtureOp:
    children: tuple[int, ...]
    log_weights: tuple[float, ...]

