"""集中式参考实现：显式枚举全部工况序列与有限差梯度。

小轨迹用它作为“集中参考值”，与轨迹 DP 的结果逐值比对；梯度用中心差分
核对 Logit 坐标上的解析梯度。长轨迹无法枚举，其正确性由小轨迹上的
枚举对照与同一 DP 内核保证。
"""
from __future__ import annotations

from itertools import product
from math import fsum
from typing import Any, Callable, Sequence

from ..logmath import ZERO, logsumexp
from .data import TrajectorySet, assemble_trajectories, resolve_boundary_evidence

__all__ = [
    'enumerate_trajectory_log_z', 'centralized_reference',
    'centralized_nll', 'finite_difference_gradients', 'max_abs_error',
]


def enumerate_trajectory_log_z(log_q: Sequence[Sequence[Sequence[float]]],
                                log_pi: Sequence[float],
                                evidence: Sequence[int | None] | None = None,
                                state_count: int | None = None,
                                max_sequences: int = 2_000_000) -> float:
    """枚举一条轨迹的全部合法边界序列，返回 ``log Z``（集中参考）。

    序列数超过 ``max_sequences`` 时直接拒绝，避免长轨迹上的指数枚举挂起；
    长轨迹应使用 :func:`posteriorfoundry.trajectory.chain.forward_backward`。
    """
    size = state_count or len(log_pi)
    boundary_ranges = []
    sequence_count = 1
    for boundary in range(len(log_q) + 1):
        known = None if evidence is None else evidence[boundary]
        choices = range(size) if known is None else (known,)
        boundary_ranges.append(choices)
        sequence_count *= len(tuple(choices))
    if sequence_count > max_sequences:
        raise ValueError(
            f'enumeration budget exceeded: {sequence_count} boundary sequences '
            f'> {max_sequences}; use the forward-backward DP for long trajectories')
    log_weights: list[float] = []
    for sequence in product(*boundary_ranges):
        weight = log_pi[sequence[0]]
        if weight == ZERO:
            continue
        for t, matrix in enumerate(log_q):
            cell = matrix[sequence[t]][sequence[t + 1]]
            if cell == ZERO:
                weight = ZERO
                break
            weight += cell
        if weight != ZERO:
            log_weights.append(weight)
    return logsumexp(log_weights)


def centralized_nll(model, payload: Any, logits: Sequence[float] | None = None,
                    *, numbering: str = 'auto') -> tuple[float, dict[str, float]]:
    """用枚举参考计算全批 NLL 与逐轨迹损失。

    因子矩阵仍由共享电路在当前 Logit 下求值（电路评分是既有库能力），
    但轨迹求和走显式序列枚举，与前向-后向 DP 是两条独立路径。
    """
    dataset = payload if isinstance(payload, TrajectorySet) else \
        assemble_trajectories(payload, numbering=numbering)
    runtime, vector = model.runtime_program(logits)
    log_pi, _ = model.initial_log_probs(vector)
    total = 0.0
    losses: dict[str, float] = {}
    for trajectory in dataset.trajectories:
        evidence = resolve_boundary_evidence(trajectory, model.state_names)
        q_matrix, _ = model._segment_factors(runtime, trajectory, evidence)
        log_z = enumerate_trajectory_log_z(q_matrix, log_pi, evidence,
                                            model.state_count)
        if log_z == ZERO:
            from .data import TrajectoryImpossibleError
            raise TrajectoryImpossibleError(
                'centralized reference found no compatible explanation',
                trajectory.trajectory_id)
        loss = -log_z
        losses[trajectory.trajectory_id] = loss
        total += loss
    return total, losses


def centralized_reference(model, payload: Any, logits: Sequence[float] | None = None,
                          *, numbering: str = 'auto') -> dict[str, Any]:
    """返回集中参考的逐轨迹损失、全批 NLL 与（可选）有限差梯度。"""
    total, losses = centralized_nll(model, payload, logits, numbering=numbering)
    return {'sum_nll': total, 'losses': losses, 'logits': tuple(
        logits if logits is not None else model.scheme.initial_vector())}


def finite_difference_gradients(loss_function: Callable[[tuple[float, ...]], float],
                                logits: Sequence[float],
                                *, epsilon: float = 1e-6,
                                coordinates: Sequence[int] | None = None,
                                order: int = 2) -> tuple[float, ...]:
    """数值梯度；``order=2`` 为中心差分，``order=4`` 为五点四阶差分。

    ``coordinates`` 给定时只计算这些坐标（其余返回 0）。
    """
    base = tuple(logits)
    indices = range(len(base)) if coordinates is None else tuple(coordinates)
    result = [0.0] * len(base)
    if order == 2:
        for index in indices:
            shifted_up = list(base)
            shifted_down = list(base)
            shifted_up[index] += epsilon
            shifted_down[index] -= epsilon
            up = loss_function(tuple(shifted_up))
            down = loss_function(tuple(shifted_down))
            result[index] = (up - down) / (2.0 * epsilon)
    elif order == 4:
        # f'(x) ≈ (f(x-2h) - 8f(x-h) + 8f(x+h) - f(x+2h)) / (12h)
        h = epsilon
        for index in indices:
            values = []
            for step in (-2, -1, 1, 2):
                perturbed = list(base)
                perturbed[index] += step * h
                values.append(loss_function(tuple(perturbed)))
            f_m2, f_m1, f_p1, f_p2 = values
            result[index] = (f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * h)
    else:
        raise ValueError('order must be 2 or 4')
    return tuple(result)


def max_abs_error(expected: Sequence[float], actual: Sequence[float]) -> float:
    if len(expected) != len(actual):
        raise ValueError('vector length mismatch')
    return max((abs(a - b) for a, b in zip(expected, actual)), default=0.0)


def fsum_errors(values: Sequence[float]) -> float:
    return fsum(values)
