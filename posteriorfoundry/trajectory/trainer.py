"""轨迹联合训练器：全批/分批累积共享 Logit 梯度并做普通梯度下降。

分批（把轨迹切成若干批次分别评估再求和）与一次性全批评估得到的损失和
梯度在浮点容差内一致；分站划分与段到达顺序只影响规范排序，不影响结果。
"""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum, sqrt
from typing import Any, Sequence

from .data import TrajectorySet, assemble_trajectories
from .circuit import CircuitFactorModel, TrajectoryEvaluation

__all__ = ['TrainingReport', 'TrajectoryTrainer', 'accumulate_batches',
           'train_joint_trajectories']


@dataclass(frozen=True)
class TrainingReport:
    history: tuple[float, ...]
    logits: tuple[float, ...]
    evaluation: TrajectoryEvaluation
    steps: int
    learning_rate: float


def accumulate_batches(
    model: CircuitFactorModel,
    payload: Any,
    *,
    batch_size: int | None = None,
    logits: Sequence[float] | None = None,
    reduction: str = 'sum',
    numbering: str = 'auto',
) -> TrajectoryEvaluation:
    """按轨迹分批评估并把逐轨迹损失与共享梯度累加为一次全批结果。

    ``batch_size=None`` 表示单批；分批只改变累加顺序，数学上与全批相同。
    返回的 ``losses`` 仍按轨迹身份给出，便于跨批次/跨分站对齐。
    """
    if reduction != 'sum':
        raise ValueError('batch accumulation currently supports reduction="sum"; '
                         'mean can be obtained by scaling the returned evaluation')
    dataset = payload if isinstance(payload, TrajectorySet) else \
        assemble_trajectories(payload, numbering=numbering)
    trajectories = dataset.trajectories
    if batch_size is not None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('batch_size must be a positive integer or None')

    vector = tuple(logits) if logits is not None else model.scheme.initial_vector()
    if len(vector) != model.scheme.size:
        raise ValueError(f'expected {model.scheme.size} logits, got {len(vector)}')

    losses: dict[str, float] = {}
    gradient_sum = [0.0] * model.scheme.size
    total = 0.0
    batch_size_effective = len(trajectories) if batch_size is None else batch_size
    for start in range(0, len(trajectories), batch_size_effective):
        batch = TrajectorySet(trajectories[start:start + batch_size_effective],
                              dataset.stations)
        result = model.evaluate(batch, vector, reduction='sum')
        losses.update(result.losses)
        total += result.sum_nll
        for index, value in enumerate(result.sum_gradients):
            gradient_sum[index] += value

    group_gradients: dict[str, tuple[float, ...]] = {}
    offset = 0
    for group in model.scheme.groups:
        group_gradients[group.name] = tuple(
            gradient_sum[offset + index] for index in range(group.trainable_count))
        offset += group.trainable_count
    return TrajectoryEvaluation(
        losses=losses,
        sum_nll=total,
        nll=total,
        reduction='sum',
        logits=vector,
        gradients=tuple(gradient_sum),
        sum_gradients=tuple(gradient_sum),
        group_gradients=group_gradients,
        scheme=model.scheme,
        trajectory_count=len(trajectories),
    )


class TrajectoryTrainer:
    """持有 Logit 参数向量的简单全批梯度下降训练器。"""

    def __init__(self, model: CircuitFactorModel, *, learning_rate: float = 0.1,
                 gradient_clip: float | None = None):
        if not isinstance(learning_rate, (int, float)) or isinstance(learning_rate, bool) \
                or learning_rate <= 0 or learning_rate != learning_rate:
            raise ValueError('learning_rate must be a positive finite number')
        if gradient_clip is not None and (gradient_clip <= 0 or gradient_clip != gradient_clip):
            raise ValueError('gradient_clip must be positive and finite')
        self.model = model
        self.learning_rate = float(learning_rate)
        self.gradient_clip = gradient_clip
        self.logits: tuple[float, ...] = model.scheme.initial_vector()

    def evaluate(self, payload: Any, *, batch_size: int | None = None,
                 numbering: str = 'auto') -> TrajectoryEvaluation:
        if batch_size is None:
            return self.model.evaluate(payload, self.logits, numbering=numbering)
        return accumulate_batches(self.model, payload, batch_size=batch_size,
                                  logits=self.logits, numbering=numbering)

    def step(self, payload: Any, *, batch_size: int | None = None,
             numbering: str = 'auto') -> TrajectoryEvaluation:
        result = self.evaluate(payload, batch_size=batch_size, numbering=numbering)
        gradient = list(result.gradients)
        if self.gradient_clip is not None:
            norm = sqrt(fsum(value * value for value in gradient))
            if norm > self.gradient_clip and norm > 0:
                scale = self.gradient_clip / norm
                gradient = [value * scale for value in gradient]
        self.logits = tuple(
            value - self.learning_rate * gradient[index]
            for index, value in enumerate(self.logits)
        )
        return result

    def fit(self, payload: Any, steps: int = 50, *, batch_size: int | None = None,
            numbering: str = 'auto', record_every: int = 1) -> TrainingReport:
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError('steps must be a nonnegative integer')
        if isinstance(record_every, bool) or not isinstance(record_every, int) \
                or record_every < 1:
            raise ValueError('record_every must be a positive integer')
        history: list[float] = []
        last = None
        for iteration in range(steps):
            last = self.step(payload, batch_size=batch_size, numbering=numbering)
            if iteration % record_every == 0 or iteration == steps - 1:
                history.append(last.nll)
        final = self.evaluate(payload, batch_size=batch_size, numbering=numbering)
        history.append(final.nll)
        return TrainingReport(
            history=tuple(history),
            logits=self.logits,
            evaluation=final,
            steps=steps,
            learning_rate=self.learning_rate,
        )


def train_joint_trajectories(
    program,
    payload: Any,
    state_names: Sequence[str],
    *,
    initial_probabilities: Sequence[float] | None = None,
    steps: int = 50,
    learning_rate: float = 0.1,
    batch_size: int | None = None,
    state_variable: str | None = None,
    entry_variable: str | None = None,
    train_initial: bool = True,
    conditional_entry: bool = True,
    numbering: str = 'auto',
) -> TrainingReport:
    """一步到位的联合训练便捷入口，返回损失轨迹与最终评估。"""
    model = CircuitFactorModel(
        program, state_names,
        state_variable=state_variable,
        entry_variable=entry_variable,
        initial_probabilities=initial_probabilities,
        train_initial=train_initial,
        conditional_entry=conditional_entry,
    )
    trainer = TrajectoryTrainer(model, learning_rate=learning_rate)
    return trainer.fit(payload, steps=steps, batch_size=batch_size,
                        numbering=numbering)
