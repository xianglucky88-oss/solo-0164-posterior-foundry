"""交接工况链上的前向-后向动态规划。

一条轨迹有 N 段、N+1 个交接点（边界 0 为初始工况）。每段给出
``log_q[t][a][b] = log P(读数_t, 离开工况=b | 进入工况=a)``，初始分布给出
``log_pi[a]``。已知工况以证据掩码固定对应坐标，缺记工况对全部状态求和。

复杂度 O(N·S²)、消息存储 O(N·S)，不需要枚举 S^N 条完整工况序列。
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp
from typing import Sequence

from ..logmath import ZERO, logsumexp

__all__ = ['ChainResult', 'forward_backward', 'masked_potentials',
           'chain_nll', 'safe_exp']


def safe_exp(value: float) -> float:
    if value == ZERO or value != value:  # -inf 或 NaN
        return 0.0
    return exp(value)


def masked_potentials(log_q: Sequence[Sequence[Sequence[float]]],
                      log_pi: Sequence[float],
                      evidence: Sequence[int | None] | None = None):
    """把已知交接点证据折进初始势与逐段对数因子。

    返回 ``(h0, masked_q)``：``h0[a] = log pi[a] + M_0[a]``，
    ``masked_q[t][a][b] = log_q[t][a][b] + M_{t-1}[a] + M_t[b]``，
    其中 M_k 在证据坐标处为 0、其余为 -inf。
    """
    state_count = len(log_pi)
    segment_count = len(log_q)
    expected_boundaries = segment_count + 1
    if evidence is not None and len(evidence) != expected_boundaries:
        raise ValueError('evidence must provide one coordinate per boundary '
                         f'(length {expected_boundaries})')

    def mask_at(boundary: int, state: int) -> float:
        if evidence is None:
            return 0.0
        known = evidence[boundary]
        return 0.0 if known is None or known == state else ZERO

    h0 = tuple(log_pi[a] + mask_at(0, a) for a in range(state_count))
    masked_q: list[tuple[tuple[float, ...], ...]] = []
    for t, matrix in enumerate(log_q):
        rows: list[tuple[float, ...]] = []
        for a in range(state_count):
            entry_mask = mask_at(t, a)
            row: list[float] = []
            for b in range(state_count):
                value = matrix[a][b] + entry_mask + mask_at(t + 1, b)
                row.append(value)
            rows.append(tuple(row))
        masked_q.append(tuple(rows))
    return h0, tuple(masked_q)


@dataclass(frozen=True)
class ChainResult:
    log_z: float
    log_alpha: tuple[tuple[float, ...], ...]
    log_beta: tuple[tuple[float, ...], ...]
    edge_marginals: tuple[tuple[tuple[float, ...], ...], ...]
    initial_marginals: tuple[float, ...]

    @property
    def nll(self) -> float:
        """单条轨迹的负对数似然 ``-log Z``；零解释时为 +inf。"""
        return float('inf') if self.log_z == ZERO else -self.log_z


def forward_backward(log_q: Sequence[Sequence[Sequence[float]]],
                    log_pi: Sequence[float],
                    evidence: Sequence[int | None] | None = None,
                    ) -> ChainResult | None:
    """运行前向-后向 DP；轨迹不存在相容解释时返回 ``None``。"""
    state_count = len(log_pi)
    if state_count < 1:
        raise ValueError('state vocabulary must be nonempty')
    if len(log_q) == 0:
        raise ValueError('a trajectory must contain at least one segment')
    for matrix in log_q:
        if len(matrix) != state_count or any(len(row) != state_count for row in matrix):
            raise ValueError('each segment log-factor matrix must be S x S')

    h0, q = masked_potentials(log_q, log_pi, evidence)

    log_alpha: list[tuple[float, ...]] = [h0]
    for t in range(len(q)):
        matrix = q[t]
        previous = log_alpha[-1]
        current = tuple(
            logsumexp(previous[a] + matrix[a][b] for a in range(state_count))
            for b in range(state_count)
        )
        log_alpha.append(current)

    log_z = logsumexp(log_alpha[-1])
    if log_z == ZERO:
        return None

    log_beta: list[tuple[float, ...]] = [None] * (len(q) + 1)  # type: ignore[list-item]
    log_beta[len(q)] = (0.0,) * state_count
    for t in range(len(q), 0, -1):
        matrix = q[t - 1]
        following = log_beta[t]
        log_beta[t - 1] = tuple(
            logsumexp(matrix[a][b] + following[b] for b in range(state_count))
            for a in range(state_count)
        )

    initial_marginals = tuple(
        safe_exp(log_alpha[0][a] + log_beta[0][a] - log_z)
        for a in range(state_count)
    )
    edge_marginals: list[tuple[tuple[float, ...], ...]] = []
    for t, matrix in enumerate(q):
        alpha_previous = log_alpha[t]
        beta_next = log_beta[t + 1]
        edge = tuple(
            tuple(safe_exp(alpha_previous[a] + matrix[a][b]
                            + beta_next[b] - log_z)
                  for b in range(state_count))
            for a in range(state_count)
        )
        edge_marginals.append(edge)

    return ChainResult(
        log_z=log_z,
        log_alpha=tuple(log_alpha),
        log_beta=tuple(log_beta),
        edge_marginals=tuple(edge_marginals),
        initial_marginals=initial_marginals,
    )


def chain_nll(log_q: Sequence[Sequence[Sequence[float]]],
              log_pi: Sequence[float],
              evidence: Sequence[int | None] | None = None) -> float:
    """只取轨迹负对数似然；零解释抛出 ``ValueError``。"""
    result = forward_backward(log_q, log_pi, evidence)
    if result is None:
        raise ValueError('trajectory has no compatible state explanation')
    return result.nll
