"""定义变量及状态词表。"""
from dataclasses import dataclass

@dataclass(frozen=True)
class Variable:
    name: str
    states: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, 'states', tuple(self.states))
        if any(not isinstance(value, str) or not value for value in (self.name, *self.states)):
            raise ValueError('variable name and states must be nonempty strings')
        if not self.states or len(self.states) != len(set(self.states)):
            raise ValueError('variable states must be nonempty and unique')

