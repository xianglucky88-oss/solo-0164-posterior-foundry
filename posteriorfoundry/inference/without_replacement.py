"""无放回场景抽取入口别名。

实现见 :mod:`posteriorfoundry.inference.scenarios`。
"""
from .scenarios import (
    QueryIdentityError,
    ScenarioDelivery,
    ScenarioExhausted,
    ScenarioRegistry,
    ScenarioSampler,
    ScenarioSession,
    WithoutReplacementSampler,
    draw_scenarios,
    enumerate_scenarios,
    sample_scenarios,
    sample_without_replacement,
    unique_samples,
)

__all__ = [
    'QueryIdentityError', 'ScenarioDelivery', 'ScenarioExhausted',
    'ScenarioRegistry', 'ScenarioSampler', 'ScenarioSession',
    'WithoutReplacementSampler', 'draw_scenarios', 'enumerate_scenarios',
    'sample_scenarios', 'sample_without_replacement', 'unique_samples',
]
