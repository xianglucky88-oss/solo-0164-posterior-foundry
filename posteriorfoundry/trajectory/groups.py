"""权重组与 Logit 坐标参数化。

每个权重组对应一张归一化概率表（电路的分类叶表或混合权重表，以及初始
工况分布）。表中概率恒为 0 的选项是**结构零**：没有可训练 Logit 坐标，
始终保持零概率；其余“正的可训练选项”各有一个 Logit，组内用 softmax
归一化。因此给定 Logit 向量重建出的概率表与原电路表在结构零处完全一致。
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, fsum, isfinite, log
from typing import Sequence

from ..logmath import ZERO, logsumexp

__all__ = ['WeightGroup', 'ParameterScheme', 'group_from_log_table',
           'softmax_log_probs', 'logit_gradients_for_group']


@dataclass(frozen=True)
class WeightGroup:
    """一个权重组。

    ``size`` 是完整选项数（含结构零）；``positive`` 是正的可训练选项在
    原表中的下标，Logit 向量按此顺序排列；``initial_logits`` 与之一一对应。
    """

    name: str
    size: int
    positive: tuple[int, ...]
    initial_logits: tuple[float, ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('weight group name must be a nonempty string')
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 1:
            raise ValueError('group size must be a positive integer')
        positive = tuple(self.positive)
        if not positive or len(set(positive)) != len(positive):
            raise ValueError(f'group {self.name!r} must have distinct positive options')
        if any(not isinstance(index, int) or isinstance(index, bool)
               or not 0 <= index < self.size for index in positive):
            raise ValueError(f'group {self.name!r} has invalid positive option indices')
        logits = tuple(self.initial_logits)
        if len(logits) != len(positive):
            raise ValueError(f'group {self.name!r}: initial logits length mismatch')
        if any(not isfinite(value) for value in logits):
            raise ValueError(f'group {self.name!r}: initial logits must be finite')
        object.__setattr__(self, 'positive', positive)
        object.__setattr__(self, 'initial_logits', logits)

    @property
    def trainable_count(self) -> int:
        return len(self.positive)


def group_from_log_table(name: str, log_table: Sequence[float]) -> WeightGroup:
    """从编译后的对数概率表派生权重组。

    对数为 ``-inf``（原概率恰为 0）的位置视为结构零，其余为正的可训练
    选项；初始 Logit 取原对数概率，使初始 softmax 恰好还原原表。
    """
    table = tuple(log_table)
    positive = tuple(index for index, value in enumerate(table) if value != ZERO)
    if not positive:
        raise ValueError(f'weight group {name!r} has no positive options')
    initial = tuple(table[index] for index in positive)
    return WeightGroup(name=name, size=len(table), positive=positive,
                       initial_logits=initial)


def softmax_log_probs(logits: Sequence[float]) -> tuple[float, ...]:
    """对一组 Logit 做稳定 softmax，返回各项的对数概率。"""
    total = logsumexp(tuple(logits))
    return tuple(value - total for value in logits)


def probabilities_from_logits(logits: Sequence[float]) -> tuple[float, ...]:
    log_probs = softmax_log_probs(logits)
    return tuple(exp(value) for value in log_probs)


def logit_gradients_for_group(logp_gradients: Sequence[float],
                              logits: Sequence[float]) -> tuple[float, ...]:
    """把 ``dLoss / d log p_j`` 转换为 ``dLoss / d z_j``。

    对组内正选项有 ``log p_j = z_j - logsumexp(z)``，故
    ``dz_j = g_j - p_j * sum_k g_k``。结构零没有 Logit 坐标，其梯度不参与。
    """
    log_probs = softmax_log_probs(logits)
    probs = tuple(exp(value) for value in log_probs)
    total = fsum(logp_gradients)
    return tuple(gradient - probs[index] * total
                 for index, gradient in enumerate(logp_gradients))


class ParameterScheme:
    """按固定顺序拼接所有权重组 Logit 坐标的参数方案。"""

    def __init__(self, groups: Sequence[WeightGroup]):
        self.groups: tuple[WeightGroup, ...] = tuple(groups)
        if not self.groups:
            raise ValueError('parameter scheme requires at least one weight group')
        names = [group.name for group in self.groups]
        if len(set(names)) != len(names):
            raise ValueError('weight group names must be unique')
        self.offsets: dict[str, int] = {}
        offset = 0
        for group in self.groups:
            self.offsets[group.name] = offset
            offset += group.trainable_count
        self.size = offset

    def initial_vector(self) -> tuple[float, ...]:
        result: list[float] = []
        for group in self.groups:
            result.extend(group.initial_logits)
        return tuple(result)

    def split_logits(self, vector: Sequence[float]) -> dict[str, tuple[float, ...]]:
        if len(vector) != self.size:
            raise ValueError(f'logit vector length {len(vector)} != scheme size {self.size}')
        return {
            group.name: tuple(vector[self.offsets[group.name]:
                                      self.offsets[group.name] + group.trainable_count])
            for group in self.groups
        }

    def log_prob_tables(self, vector: Sequence[float]) -> list[tuple[float, ...]]:
        """重建每个组的完整对数概率表；结构零位置恒为 ``-inf``。"""
        pieces = self.split_logits(vector)
        tables: list[tuple[float, ...]] = []
        for group in self.groups:
            log_positive = softmax_log_probs(pieces[group.name])
            table = [ZERO] * group.size
            for index, log_prob in zip(group.positive, log_positive):
                table[index] = log_prob
            tables.append(tuple(table))
        return tables

    def probabilities(self, vector: Sequence[float]) -> list[tuple[float, ...]]:
        return [tuple(exp(value) if value != ZERO else 0.0 for value in table)
                for table in self.log_prob_tables(vector)]

    def logit_gradients(self, vector: Sequence[float],
                        group_logp_grads: Sequence[Sequence[float]]) -> tuple[float, ...]:
        """把各组完整表坐标上的梯度汇总为扁平 Logit 梯度向量。"""
        if len(group_logp_grads) != len(self.groups):
            raise ValueError('one log-prob gradient row per weight group is required')
        pieces = self.split_logits(vector)
        flat: list[float] = []
        for group, grads in zip(self.groups, group_logp_grads):
            grads = tuple(grads)
            if len(grads) != group.size:
                raise ValueError(
                    f'group {group.name!r}: expected {group.size} log-prob gradients, '
                    f'got {len(grads)}')
            positive_grads = tuple(grads[index] for index in group.positive)
            flat.extend(logit_gradients_for_group(positive_grads, pieces[group.name]))
        return tuple(flat)

    def group_logit_gradients(self, vector: Sequence[float],
                               group_logp_grads: Sequence[Sequence[float]]
                               ) -> dict[str, tuple[float, ...]]:
        pieces = self.split_logits(vector)
        result: dict[str, tuple[float, ...]] = {}
        for group, grads in zip(self.groups, group_logp_grads):
            positive_grads = tuple(tuple(grads)[index] for index in group.positive)
            result[group.name] = logit_gradients_for_group(
                positive_grads, pieces[group.name])
        return result
