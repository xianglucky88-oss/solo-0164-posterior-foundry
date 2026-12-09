"""区分分类叶、互斥作用域乘积与混合节点。"""
from dataclasses import dataclass
from typing import Optional, Tuple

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
    # 可选的配方共享标注：recipe 是配方组身份；options 是与 children 槽位
    # 逐一对齐的选项身份。同一 recipe 名出现在多个混合节点上即表示这些位置
    # 按选项身份共享一份权重。留空时该混合节点保持独立参数生命期。
    recipe: Optional[str] = None
    options: Optional[Tuple[str, ...]] = None

    def __post_init__(self):
        object.__setattr__(self, 'children', tuple(self.children))
        object.__setattr__(self, 'weights', tuple(self.weights))
        if self.options is not None:
            object.__setattr__(self, 'options', tuple(self.options))
