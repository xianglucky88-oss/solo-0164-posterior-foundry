"""集中暴露面向调用者的定义及查询入口。"""
from .domain import Variable
from .node import Leaf, Product, Mixture
from .definition import Definition
from .compile import compile_circuit
from .inference.likelihood import log_likelihood
from .inference.posterior import marginals
from .learning.fit import fit
from .vtree import VTree, build_vtree, validate_contract, ContractViolation
from .inference.dependence import (
    dependency_distance, DependencyDistance, ZeroMassEvidenceError,
)
from .inference.stations import ObservationRecord, ConflictRecord, consolidate
from .inference.dependence_batch import (
    batch_dependency_distance, BatchDependencyResult, SampleDistance, ZeroMassSample,
)
from .dependence_example import dependence_example

__all__ = ['Variable', 'Leaf', 'Product', 'Mixture', 'Definition', 'compile_circuit',
           'log_likelihood', 'marginals', 'fit', 'VTree', 'build_vtree',
           'validate_contract', 'ContractViolation', 'dependency_distance',
           'DependencyDistance', 'ZeroMassEvidenceError', 'ObservationRecord',
           'ConflictRecord', 'consolidate', 'batch_dependency_distance',
           'BatchDependencyResult', 'SampleDistance', 'ZeroMassSample',
           'dependence_example']
