"""离线确定性样例与自检：分站轨迹、结构零、缺记交接、参考值对照。

运行 ``python3 -B -m posteriorfoundry trajectory`` 会输出一份 JSON 报告，
其中包含：

* DP 逐轨迹损失 / 全批 NLL 对显式枚举集中参考的最大绝对误差；
* Logit 解析梯度对中心有限差梯度的最大绝对误差；
* 改变分站划分、段到达顺序、批次大小后的一致性误差；
* 长轨迹（不枚举序列）的耗时与梯度抽查；
* 重复段号、缺段、无解释轨迹三类报错信息；
* 若干步 Logit 梯度下降的损失轨迹。
"""
from __future__ import annotations

import time
from random import Random
from typing import Any

from ..compile import compile_circuit
from ..definition import Definition
from ..domain import Variable
from ..node import Leaf, Product, Mixture
from .data import (
    assemble_trajectories, DuplicateSegmentError, MissingSegmentError,
    TrajectoryImpossibleError,
)
from .circuit import CircuitFactorModel
from .trainer import TrajectoryTrainer, accumulate_batches
from .reference import centralized_nll, finite_difference_gradients, max_abs_error

STATE_NAMES = ('stopped', 'running', 'fault')
READING_VIBRATION = ('low', 'high')
READING_TEMPERATURE = ('normal', 'warm', 'hot')
STATIONS = ('station-alpha', 'station-beta', 'station-gamma')


def build_demo_circuit():
    """三工况 × 两读数通道的共享段电路。

    三个混合工况分支各自拥有进入/离开/温度叶，振动叶被三个分支共享
    （一个参数节点汇总三条父路径）；应力分支的进入与离开表各含一个
    结构零。
    """
    variables = (
        Variable('entry', STATE_NAMES),
        Variable('exit', STATE_NAMES),
        Variable('vibration', READING_VIBRATION),
        Variable('temperature', READING_TEMPERATURE),
    )
    nodes = {
        # 分支 steady
        'entry_steady': Leaf('entry', (0.70, 0.25, 0.05)),
        'exit_steady': Leaf('exit', (0.80, 0.18, 0.02)),
        'temp_steady': Leaf('temperature', (0.85, 0.12, 0.03)),
        # 分支 transition
        'entry_transition': Leaf('entry', (0.20, 0.60, 0.20)),
        'exit_transition': Leaf('exit', (0.15, 0.60, 0.25)),
        'temp_transition': Leaf('temperature', (0.20, 0.50, 0.30)),
        # 分支 stress（含结构零）
        'entry_stress': Leaf('entry', (0.00, 0.40, 0.60)),
        'exit_stress': Leaf('exit', (0.00, 0.30, 0.70)),
        'temp_stress': Leaf('temperature', (0.05, 0.25, 0.70)),
        # 三分支共享的振动读数叶
        'vibration_shared': Leaf('vibration', (0.55, 0.45)),
        # 乘积分支（作用域互不重叠）
        'branch_steady': Product(
            ('entry_steady', 'exit_steady', 'vibration_shared', 'temp_steady')),
        'branch_transition': Product(
            ('entry_transition', 'exit_transition', 'vibration_shared',
             'temp_transition')),
        'branch_stress': Product(
            ('entry_stress', 'exit_stress', 'vibration_shared', 'temp_stress')),
        'segment_root': Mixture(
            ('branch_steady', 'branch_transition', 'branch_stress'),
            (0.60, 0.25, 0.15)),
    }
    return compile_circuit(Definition(variables, nodes, 'segment_root'))


def _sample_readings(rng: Random) -> dict[str, str]:
    return {
        'vibration': rng.choice(READING_VIBRATION),
        'temperature': rng.choice(READING_TEMPERATURE),
    }


def build_demo_payload(seed: int = 20261210):
    """生成按三个站保存、段到达顺序打乱、部分交接缺记的轨迹数据。"""
    rng = Random(seed)
    lengths = {'T-01': 3, 'T-02': 5, 'T-03': 2, 'T-04': 6, 'T-05': 4}
    station_map: dict[str, list[dict[str, Any]]] = {station: [] for station in STATIONS}
    flat: list[dict[str, Any]] = []
    for trajectory_id, declared in lengths.items():
        # 生成一条真实边界序列用于决定哪些交接已知；其余缺记。
        # 初始边界只从初始分布的正选项中抽取（fault 是结构零）。
        hidden = [rng.randrange(2)] + [rng.randrange(len(STATE_NAMES))
                                       for _ in range(declared)]
        for position in range(1, declared + 1):
            station = STATIONS[(position + len(trajectory_id)) % len(STATIONS)]
            record: dict[str, Any] = {
                'trajectory_id': trajectory_id,
                'segment_number': position,
                'declared_count': declared,
                'station': station,
                'readings': _sample_readings(rng),
            }
            # 约一半交接点有记录；第 1 段进入工况偶尔已知。
            if position == 1 and rng.random() < 0.6:
                record['entry_state'] = STATE_NAMES[hidden[0]]
            if rng.random() < 0.55:
                record['exit_state'] = STATE_NAMES[hidden[position]]
            # 跨站到达顺序故意打乱：追加到扁平列表后再 shuffle。
            flat.append(record)
            station_map[station].append(dict(record))
    rng.shuffle(flat)
    # 让每个站的列表顺序也不同于段号顺序。
    for records in station_map.values():
        rng.shuffle(records)
    return {'station_map': station_map, 'flat_shuffled': flat}


def build_model(program=None):
    program = program or build_demo_circuit()
    return CircuitFactorModel(
        program,
        STATE_NAMES,
        state_variable='exit',
        entry_variable='entry',
        initial_probabilities=(0.72, 0.28, 0.0),  # 初始 fault 为结构零
        train_initial=True,
        conditional_entry=True,
        name='demo-shared-segment-circuit',
    )


def _gradient_fd_max(model, dataset, z, coordinates=None, epsilon=1e-4,
                     loss_function=None, order=4):
    if loss_function is None:
        def loss_function(vector):
            return centralized_nll(model, dataset, vector)[0]

    analytic = model.evaluate(dataset, z, reduction='sum')
    fd = finite_difference_gradients(loss_function, z, epsilon=epsilon,
                                     coordinates=coordinates, order=order)
    if coordinates is None:
        return max_abs_error(analytic.sum_gradients, fd), fd, analytic
    return max(abs(analytic.sum_gradients[i] - fd[i]) for i in coordinates), fd, analytic


def _error_case(fn):
    try:
        fn()
    except Exception as exc:  # 自检需要把报错信息带回报告
        return {'type': type(exc).__name__, 'message': str(exc)}
    return {'type': None, 'message': 'ERROR NOT RAISED'}


def run_fit_demo(steps: int = 40, learning_rate: float = 0.2):
    """``trajectory_fit`` 工作流：在分站样例上做 Logit 梯度下降并返回轨迹。"""
    demo = build_demo_payload()
    dataset = assemble_trajectories(demo['station_map'])
    model = build_model()
    initial = model.evaluate(dataset)
    trainer = TrajectoryTrainer(model, learning_rate=learning_rate)
    report = trainer.fit(dataset, steps=steps)
    return {
        'workflow': 'trajectory_fit',
        'trajectory_count': len(dataset),
        'logit_dimension': model.scheme.size,
        'initial_nll': initial.sum_nll,
        'final_nll': report.evaluation.nll,
        'history': list(report.history),
        'final_per_trajectory_losses': dict(report.evaluation.losses),
        'final_gradient_norm': sum(g * g for g in report.evaluation.gradients) ** 0.5,
        'decreased': report.evaluation.nll < initial.sum_nll,
    }


def run_self_check(long_segments: int = 200) -> dict[str, Any]:
    started = time.perf_counter()
    demo = build_demo_payload()
    station_map = demo['station_map']
    flat_shuffled = demo['flat_shuffled']

    model = build_model()
    z0 = model.scheme.initial_vector()
    dataset_station = assemble_trajectories(station_map)
    dataset_flat = assemble_trajectories(flat_shuffled)

    # 1) DP 损失 vs 显式枚举集中参考。
    evaluation = model.evaluate(dataset_station, z0)
    ref_total, ref_losses = centralized_nll(model, dataset_station, z0)
    loss_errors = {
        tid: abs(evaluation.losses[tid] - ref_losses[tid])
        for tid in evaluation.losses
    }
    loss_max = max(loss_errors.values())
    total_error = abs(evaluation.sum_nll - ref_total)

    # 2) 全部 Logit 坐标的解析梯度 vs 中心差分。
    grad_fd_max, fd_grad, _ = _gradient_fd_max(model, dataset_station, z0)
    grad_analytic = evaluation.sum_gradients

    # 3) 分站 / 到达顺序 / 批次一致性。
    eval_flat = model.evaluate(dataset_flat, z0)
    order_loss_max = max(
        abs(evaluation.losses[tid] - eval_flat.losses[tid])
        for tid in evaluation.losses)
    order_grad_max = max_abs_error(evaluation.sum_gradients, eval_flat.sum_gradients)

    # 换一种分站划分：把每条记录的站号按段号循环重分配。
    repartitioned: dict[str, list[dict[str, Any]]] = {s: [] for s in STATIONS}
    for record in flat_shuffled:
        new_station = STATIONS[record['segment_number'] % len(STATIONS)]
        moved = dict(record)
        moved['station'] = new_station
        repartitioned[new_station].append(moved)
    dataset_repart = assemble_trajectories(repartitioned)
    eval_repart = model.evaluate(dataset_repart, z0)
    station_loss_max = max(
        abs(evaluation.losses[tid] - eval_repart.losses[tid])
        for tid in evaluation.losses)
    station_grad_max = max_abs_error(evaluation.sum_gradients,
                                     eval_repart.sum_gradients)

    batch_eval = accumulate_batches(model, dataset_station, batch_size=2, logits=z0)
    batch_loss_max = max(
        abs(evaluation.losses[tid] - batch_eval.losses[tid])
        for tid in evaluation.losses)
    batch_grad_max = max_abs_error(evaluation.sum_gradients, batch_eval.gradients)

    # 4) 长轨迹可核算：构造一条 N 段、交接全缺记的长轨迹。
    rng = Random(424242)
    long_records = [{
        'trajectory_id': 'T-LONG',
        'segment_number': position,
        'declared_count': long_segments,
        'station': STATIONS[position % len(STATIONS)],
        'readings': _sample_readings(rng),
    } for position in range(1, long_segments + 1)]
    long_dataset = assemble_trajectories(long_records)
    long_started = time.perf_counter()
    long_eval = model.evaluate(long_dataset, z0)
    long_seconds = time.perf_counter() - long_started
    long_coords = (0, model.scheme.size // 2, model.scheme.size - 1)

    def long_dp_loss(vector):
        return model.evaluate(long_dataset, tuple(vector), reduction='sum').sum_nll

    long_fd_max, _, _ = _gradient_fd_max(
        model, long_dataset, z0, coordinates=long_coords,
        loss_function=long_dp_loss)

    # 5) 报错用例。
    duplicate_payload = [{
        'trajectory_id': 'T-BAD-DUP', 'segment_number': 1, 'declared_count': 2,
        'readings': {'vibration': 'low', 'temperature': 'normal'},
    }, {
        'trajectory_id': 'T-BAD-DUP', 'segment_number': 1, 'declared_count': 2,
        'readings': {'vibration': 'high', 'temperature': 'hot'},
    }, {
        'trajectory_id': 'T-BAD-DUP', 'segment_number': 2, 'declared_count': 2,
        'readings': {'vibration': 'low', 'temperature': 'warm'},
    }]
    missing_payload = [{
        'trajectory_id': 'T-BAD-MISS', 'segment_number': 1, 'declared_count': 3,
        'readings': {'vibration': 'low', 'temperature': 'normal'},
    }, {
        'trajectory_id': 'T-BAD-MISS', 'segment_number': 3, 'declared_count': 3,
        'readings': {'vibration': 'high', 'temperature': 'hot'},
    }]
    impossible_payload = [{
        'trajectory_id': 'T-IMPOSSIBLE', 'segment_number': 1, 'declared_count': 1,
        'entry_state': 'fault',  # 初始分布中 fault 是结构零
        'readings': {'vibration': 'low', 'temperature': 'normal'},
        'station': 'station-alpha',
    }]
    duplicate_report = _error_case(lambda: assemble_trajectories(duplicate_payload))
    missing_report = _error_case(lambda: assemble_trajectories(missing_payload))
    impossible_report = _error_case(
        lambda: model.evaluate(assemble_trajectories(impossible_payload), z0))

    # 6) Logit 梯度下降应降低全批 NLL。
    trainer = TrajectoryTrainer(model, learning_rate=0.25)
    fit_report = trainer.fit(dataset_station, steps=60)
    train_initial_nll = fit_report.history[0]
    train_final_nll = fit_report.evaluation.nll

    elapsed = time.perf_counter() - started
    checks = {
        'loss_vs_enumeration_max_abs': loss_max,
        'total_nll_vs_enumeration_abs': total_error,
        'gradient_vs_finite_diff_max_abs': grad_fd_max,
        'arrival_order_loss_max_abs': order_loss_max,
        'arrival_order_grad_max_abs': order_grad_max,
        'station_partition_loss_max_abs': station_loss_max,
        'station_partition_grad_max_abs': station_grad_max,
        'batch_loss_max_abs': batch_loss_max,
        'batch_grad_max_abs': batch_grad_max,
        'long_gradient_fd_max_abs': long_fd_max,
    }
    thresholds = {
        'loss_vs_enumeration_max_abs': 1e-8,
        'total_nll_vs_enumeration_abs': 1e-8,
        'gradient_vs_finite_diff_max_abs': 1e-8,
        'arrival_order_loss_max_abs': 1e-12,
        'arrival_order_grad_max_abs': 1e-10,
        'station_partition_loss_max_abs': 1e-12,
        'station_partition_grad_max_abs': 1e-10,
        'batch_loss_max_abs': 1e-12,
        'batch_grad_max_abs': 1e-10,
        'long_gradient_fd_max_abs': 1e-7,
    }
    ok = all(value <= thresholds[name] for name, value in checks.items())
    ok = ok and train_final_nll < train_initial_nll - 1e-6
    ok = (duplicate_report['type'] == 'DuplicateSegmentError'
          and 'T-BAD-DUP' in duplicate_report['message']
          and missing_report['type'] == 'MissingSegmentError'
          and 'T-BAD-MISS' in missing_report['message']
          and impossible_report['type'] == 'TrajectoryImpossibleError'
          and 'T-IMPOSSIBLE' in impossible_report['message'])

    return {
        'ok': ok,
        'elapsed_seconds': round(elapsed, 4),
        'logit_dimension': model.scheme.size,
        'groups': [
            {'name': group.name, 'size': group.size,
             'positive_options': list(group.positive)}
            for group in model.scheme.groups
        ],
        'trajectory_losses': evaluation.losses,
        'reference_losses': ref_losses,
        'total_nll': evaluation.sum_nll,
        'reference_total_nll': ref_total,
        'gradient_sample': {
            'analytic_first_6': list(grad_analytic[:6]),
            'finite_diff_first_6': list(fd_grad[:6]),
        },
        'checks': checks,
        'thresholds': thresholds,
        'invariance': {
            'arrival_order': {'loss': order_loss_max, 'grad': order_grad_max},
            'station_partition': {'loss': station_loss_max, 'grad': station_grad_max},
            'batch_size_2': {'loss': batch_loss_max, 'grad': batch_grad_max},
        },
        'long_trajectory': {
            'segments': long_segments,
            'seconds': round(long_seconds, 4),
            'nll': long_eval.sum_nll,
            'gradient_fd_max_abs': long_fd_max,
        },
        'error_cases': {
            'duplicate': duplicate_report,
            'missing': missing_report,
            'impossible': impossible_report,
        },
        'training': {
            'steps': 60,
            'learning_rate': 0.25,
            'initial_nll': train_initial_nll,
            'final_nll': train_final_nll,
            'history_head': list(fit_report.history[:5]),
            'history_tail': list(fit_report.history[-5:]),
            'decreased': train_final_nll < train_initial_nll,
        },
    }
