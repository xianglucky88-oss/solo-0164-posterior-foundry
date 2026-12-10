"""集中暴露面向调用者的定义及查询入口。"""
from .domain import Variable
from .node import Leaf, Product, Mixture
from .definition import Definition
from .compile import compile_circuit
from .inference.likelihood import log_likelihood
from .inference.posterior import marginals
from .inference.scenarios import (
    ScenarioDelivery,
    ScenarioExhausted,
    ScenarioRegistry,
    ScenarioSampler,
    ScenarioSession,
    QueryIdentityError,
    WithoutReplacementSampler,
    RecheckRegistry,
    draw_scenarios,
    drain_scenarios,
    enumerate_scenarios,
    sample_scenarios,
    unique_samples,
    program_fingerprint,
)
from .learning.fit import fit

__all__ = ['Variable', 'Leaf', 'Product', 'Mixture', 'Definition', 'compile_circuit',
           'log_likelihood', 'marginals', 'fit',
           'ScenarioDelivery', 'ScenarioExhausted', 'ScenarioRegistry',
           'ScenarioSampler', 'ScenarioSession', 'QueryIdentityError',
           'WithoutReplacementSampler', 'RecheckRegistry', 'draw_scenarios',
           'drain_scenarios', 'enumerate_scenarios', 'sample_scenarios',
           'unique_samples', 'program_fingerprint']
