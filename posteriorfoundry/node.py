"""区分分类叶、互斥作用域乘积与混合节点。"""
from dataclasses import dataclass

@dataclass(frozen=True)
class Leaf:
    variable: str
    probabilities: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, 'probabilities', tuple(self.probabilities))

@dataclass(frozen=True)
class Product:
    children: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, 'children', tuple(self.children))

@dataclass(frozen=True)
class Mixture:
    children: tuple[str, ...]
    weights: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, 'children', tuple(self.children))
        object.__setattr__(self, 'weights', tuple(self.weights))

