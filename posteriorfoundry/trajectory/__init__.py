"""按设备轨迹身份在各站联合训练的轨迹子系统。

公开入口围绕“分站分段记录 → 轨迹装配与校验 → 共享电路段因子 → 交接链
前向-后向 → 逐轨迹损失 / 全批 NLL / Logit 坐标梯度”组织。

典型用法::

    from posteriorfoundry import compile_circuit, Definition, Variable, Leaf, ...
    from posteriorfoundry.trajectory import (
        CircuitFactorModel, assemble_trajectories,
        trajectory_loss_and_grad, TrajectoryTrainer,
    )

    dataset = assemble_trajectories(station_records)
    model = CircuitFactorModel(program, ('stopped', 'running', 'fault'),
                               state_variable='exit', entry_variable='entry',
                               initial_probabilities=(0.7, 0.3, 0.0))
    result = model.evaluate(dataset)
    print(result.losses, result.nll, result.gradients)
"""
from .data import (
    TrajectoryError, TrajectoryOrderError, DuplicateSegmentError,
    MissingSegmentError, DeclaredCountMismatchError,
    TrajectoryImpossibleError, HandoverConflictError,
    Segment, StationShard, Station, Trajectory, TrajectorySet,
    assemble_trajectories, assemble, iter_segments, normalize_state,
    resolve_boundary_evidence,
)
from .groups import WeightGroup, ParameterScheme, group_from_log_table
from .chain import ChainResult, forward_backward, chain_nll
from .circuit import (
    TrajectoryEvaluation, CircuitFactorModel, encode_cell_evidence,
    trajectory_loss_and_grad, evaluate_joint_trajectories,
)
from .trainer import (
    TrainingReport, TrajectoryTrainer, accumulate_batches,
    train_joint_trajectories,
)
from .reference import (
    enumerate_trajectory_log_z, centralized_reference, centralized_nll,
    finite_difference_gradients, max_abs_error,
)
from .demo import (
    build_demo_circuit, build_demo_payload, build_model,
    run_self_check, run_fit_demo,
)

# 常见命名别名，便于以不同习惯调用同一套实现。
TrajectoryDataset = TrajectorySet
TrajectoryData = TrajectorySet
TrajectoryBatch = TrajectorySet
TrajectoryCircuit = CircuitFactorModel
TrajectoryModel = CircuitFactorModel
JointTrajectoryModel = CircuitFactorModel
TrajectoryLoss = TrajectoryEvaluation
SegmentRecord = Segment
StationSegment = Segment
TrajectoryRecord = Trajectory
DeviceTrajectory = Trajectory
LogitGroup = WeightGroup
ParameterGroup = WeightGroup
NoExplanationError = TrajectoryImpossibleError
InvalidTrajectoryError = TrajectoryOrderError
DuplicateSegment = DuplicateSegmentError
MissingSegment = MissingSegmentError

order_trajectories = assemble_trajectories
validate_trajectories = assemble_trajectories
build_trajectories = assemble_trajectories
group_segments = assemble_trajectories
joint_loss_and_grad = trajectory_loss_and_grad
compute_trajectory_loss_and_grad = trajectory_loss_and_grad
evaluate_trajectories = trajectory_loss_and_grad
fit_trajectories = train_joint_trajectories
joint_fit = train_joint_trajectories
run_trajectory_training = train_joint_trajectories
fit_trajectory_model = train_joint_trajectories
train_trajectories = train_joint_trajectories
StationData = StationShard
TrajectoryLossResult = TrajectoryEvaluation
dp_trajectory_log_likelihood = chain_nll


def trajectory_log_likelihood(program, payload, state_names, **kwargs):
    """返回全批轨迹对数似然（NLL 的相反数）与逐轨迹对数似然字典。"""
    result = trajectory_loss_and_grad(program, payload, state_names, **kwargs)
    return -result.sum_nll, {tid: -loss for tid, loss in result.losses.items()}


__all__ = [
    # 数据与校验
    'TrajectoryError', 'TrajectoryOrderError', 'DuplicateSegmentError',
    'MissingSegmentError', 'DeclaredCountMismatchError',
    'TrajectoryImpossibleError', 'HandoverConflictError',
    'NoExplanationError', 'InvalidTrajectoryError',
    'DuplicateSegment', 'MissingSegment',
    'Segment', 'SegmentRecord', 'StationSegment', 'StationShard', 'Station',
    'StationData',
    'Trajectory', 'TrajectoryRecord', 'DeviceTrajectory',
    'TrajectorySet', 'TrajectoryDataset', 'TrajectoryData', 'TrajectoryBatch',
    'assemble_trajectories', 'assemble', 'iter_segments',
    'order_trajectories', 'validate_trajectories', 'build_trajectories',
    'group_segments',
    'normalize_state', 'resolve_boundary_evidence',
    # 参数
    'WeightGroup', 'LogitGroup', 'ParameterGroup', 'ParameterScheme',
    'group_from_log_table',
    # 链 DP
    'ChainResult', 'forward_backward', 'chain_nll', 'dp_trajectory_log_likelihood',
    # 电路模型与评估
    'TrajectoryEvaluation', 'TrajectoryLoss', 'TrajectoryLossResult',
    'CircuitFactorModel',
    'TrajectoryCircuit', 'TrajectoryModel', 'JointTrajectoryModel',
    'encode_cell_evidence',
    'trajectory_loss_and_grad', 'evaluate_joint_trajectories',
    'joint_loss_and_grad', 'compute_trajectory_loss_and_grad',
    'evaluate_trajectories', 'trajectory_log_likelihood',
    # 训练
    'TrainingReport', 'TrajectoryTrainer', 'accumulate_batches',
    'train_joint_trajectories', 'train_trajectories',
    'fit_trajectories', 'joint_fit', 'run_trajectory_training',
    'fit_trajectory_model',
    # 集中参考
    'enumerate_trajectory_log_z', 'centralized_reference', 'centralized_nll',
    'finite_difference_gradients', 'max_abs_error',
    # 离线自检样例
    'build_demo_circuit', 'build_demo_payload', 'build_model',
    'run_self_check', 'run_fit_demo',
]
