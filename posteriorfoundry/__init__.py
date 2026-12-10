"""集中暴露面向调用者的定义及查询入口。"""
from .domain import Variable
from .node import Leaf, Product, Mixture
from .definition import Definition
from .compile import compile_circuit
from .inference.likelihood import log_likelihood
from .inference.posterior import marginals
from .learning.fit import fit
from .trajectory import (
    Segment, StationShard, Station, Trajectory, TrajectorySet,
    WeightGroup, ParameterScheme,
    TrajectoryError, TrajectoryOrderError, DuplicateSegmentError,
    MissingSegmentError, DeclaredCountMismatchError,
    TrajectoryImpossibleError, HandoverConflictError,
    assemble_trajectories, forward_backward, chain_nll,
    CircuitFactorModel, TrajectoryEvaluation,
    trajectory_loss_and_grad, evaluate_joint_trajectories,
    TrajectoryTrainer, TrainingReport, accumulate_batches,
    train_joint_trajectories,
    centralized_nll, finite_difference_gradients,
    build_demo_circuit, build_demo_payload, build_model, run_self_check,
)

__all__ = ['Variable', 'Leaf', 'Product', 'Mixture', 'Definition', 'compile_circuit',
           'log_likelihood', 'marginals', 'fit',
           # 轨迹联合训练
           'Segment', 'StationShard', 'Station', 'Trajectory', 'TrajectorySet',
           'WeightGroup', 'ParameterScheme',
           'TrajectoryError', 'TrajectoryOrderError', 'DuplicateSegmentError',
           'MissingSegmentError', 'DeclaredCountMismatchError',
           'TrajectoryImpossibleError', 'HandoverConflictError',
           'assemble_trajectories', 'forward_backward', 'chain_nll',
           'CircuitFactorModel', 'TrajectoryEvaluation',
           'trajectory_loss_and_grad', 'evaluate_joint_trajectories',
           'TrajectoryTrainer', 'TrainingReport', 'accumulate_batches',
           'train_joint_trajectories',
           'centralized_nll', 'finite_difference_gradients',
           'build_demo_circuit', 'build_demo_payload', 'build_model', 'run_self_check']
