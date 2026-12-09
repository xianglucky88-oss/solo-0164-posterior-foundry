"""定义一次条件推断保留的证据和数值记录。"""
from typing import NamedTuple

class Trace(NamedTuple):
    observed: dict[str, int]
    log_scores: tuple[float, ...]

    @property
    def log_evidence(self):
        return self.log_scores[-1]

