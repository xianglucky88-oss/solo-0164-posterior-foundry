"""质检复核补取场景入口（无放回、按查询身份）。

本模块是 :mod:`posteriorfoundry.inference.scenarios` 的稳定别名路径，
便于以“复核/recheck”语义导入。
"""
from .scenarios import (
    DEFAULT_CENSUS_BUDGET,
    REGISTRY_FORMAT,
    SESSION_FORMAT,
    QueryIdentityError,
    QueryRegistry,
    RecheckBoard,
    RecheckRegistry,
    RecheckSampler,
    RecheckSession,
    ScenarioDelivery,
    ScenarioExhausted,
    ScenarioRecord,
    ScenarioRegistry,
    ScenarioSampler,
    ScenarioSession,
    UniqueScenarioSampler,
    WithoutReplacementSampler,
    draw_scenarios,
    drain_scenarios,
    enumerate_scenarios,
    fetch_scenarios,
    program_fingerprint,
    sample_scenarios,
    sample_without_replacement,
    unique_samples,
)

__all__ = [
    'DEFAULT_CENSUS_BUDGET', 'REGISTRY_FORMAT', 'SESSION_FORMAT',
    'QueryIdentityError', 'QueryRegistry', 'RecheckBoard', 'RecheckRegistry',
    'RecheckSampler', 'RecheckSession', 'ScenarioDelivery', 'ScenarioExhausted',
    'ScenarioRecord', 'ScenarioRegistry', 'ScenarioSampler', 'ScenarioSession',
    'UniqueScenarioSampler', 'WithoutReplacementSampler', 'draw_scenarios',
    'drain_scenarios', 'enumerate_scenarios', 'fetch_scenarios',
    'program_fingerprint', 'sample_scenarios', 'sample_without_replacement',
    'unique_samples',
]
