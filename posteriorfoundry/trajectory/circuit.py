"""把同一份编译电路作为每段的共享工况因子，并在轨迹链上求损失与梯度。

因子语义严格对应题目：对第 t 段，给定进入工况 ``a``，同一电路给出
“本段读数与离开工况 ``b``”的联合（条件）概率。实现上用电路的条件查询
::

    log ψ_t[a,b] = log C(读数_t, 进入=a, 离开=b) - log C(进入=a)

其中 ``C`` 是复用的 :class:`posteriorfoundry.program.Program`。若电路没有
专门的进入工况变量，则退化为 ``log C(读数_t, 离开=b)``（与进入无关）。

梯度分两层精确反传：

1. 链 DP 的边后验 ``γ_t[a,b]`` 给出 ``∂NLL/∂log ψ_t[a,b] = -γ_t[a,b]``；
2. 电路前向-反向给出每个表项对数坐标的伴随量（共享叶按全部父路径汇总，
   与库内 ``flow.reverse`` 同一套概率责任），再经组内 softmax 的雅可比
   换算为各权重组正选项的 Logit 坐标梯度；结构零没有坐标、恒为零概率。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import fsum
from typing import Any, Mapping, Sequence

from ..instructions import LeafOp, MixtureOp
from ..logmath import ZERO, safe_log
from ..inference.forward import forward
from ..inference.flow import reverse
from ..inference.leaf_states import posterior_states
from .data import (
    TrajectorySet, Segment, assemble_trajectories, resolve_boundary_evidence,
    TrajectoryImpossibleError,
)
from .groups import ParameterScheme, WeightGroup, group_from_log_table
from .chain import forward_backward

__all__ = ['TrajectoryEvaluation', 'CircuitFactorModel', 'encode_cell_evidence',
           'trajectory_loss_and_grad', 'evaluate_joint_trajectories']


@dataclass(frozen=True)
class TrajectoryEvaluation:
    """一次全轨迹集评估的结果。"""

    losses: dict[str, float]
    sum_nll: float
    nll: float
    reduction: str
    logits: tuple[float, ...]
    gradients: tuple[float, ...]
    sum_gradients: tuple[float, ...]
    group_gradients: dict[str, tuple[float, ...]]
    scheme: ParameterScheme
    trajectory_count: int

    @property
    def per_trajectory_losses(self) -> dict[str, float]:
        return dict(self.losses)


def encode_cell_evidence(program, evidence: Mapping[str, Any]) -> dict[str, int]:
    """编码电路证据，额外接受整数状态坐标（库内 encode 只接受状态名）。"""
    encoded: dict[str, int] = {}
    for name, state in evidence.items():
        if name not in program.variables:
            raise ValueError(f'unknown observed variable: {name}')
        variable = program.variables[name]
        if isinstance(state, bool):
            raise ValueError(f'state for {name!r} must be a state name or integer')
        if isinstance(state, int):
            if not 0 <= state < len(variable.states):
                raise ValueError(
                    f'state coordinate {state} out of range for variable {name!r}')
            encoded[name] = state
            continue
        try:
            encoded[name] = variable.states.index(state)
        except ValueError:
            raise ValueError(
                f'unknown state {state!r} for variable {name!r}') from None
    return encoded


class CircuitFactorModel:
    """共享电路 + 初始工况分布构成的轨迹联合模型。

    参数是 :attr:`scheme` 描述的扁平 Logit 向量：第一个组（可关闭）是初始
    工况分布，随后按指令顺序为电路中每个分类叶/混合权重表建立一个组。
    """

    def __init__(
        self,
        program,
        state_names: Sequence[str],
        *,
        state_variable: str | None = None,
        entry_variable: str | None = None,
        initial_probabilities: Sequence[float] | None = None,
        train_initial: bool = True,
        conditional_entry: bool = True,
        name: str = 'circuit-trajectory-model',
    ):
        self.program = program
        self.name = name
        self.state_names = tuple(str(state) for state in state_names)
        if len(self.state_names) < 1 or len(set(self.state_names)) != len(self.state_names):
            raise ValueError('state vocabulary must be nonempty and unique')
        self.state_count = len(self.state_names)

        self.exit_variable = self._resolve_variable(state_variable, 'exit/handover')
        if entry_variable is not None and entry_variable not in program.variables:
            raise ValueError(f'unknown entry state variable: {entry_variable}')
        self.entry_variable = entry_variable
        self.conditional_entry = bool(conditional_entry and entry_variable is not None)

        if initial_probabilities is None:
            initial_probabilities = (1.0 / self.state_count,) * self.state_count
        initial_probabilities = tuple(float(value) for value in initial_probabilities)
        if len(initial_probabilities) != self.state_count:
            raise ValueError('initial_probabilities length must match state vocabulary')
        if any(not isinstance(value, float) or value != value or value < 0
               for value in initial_probabilities):
            raise ValueError('initial probabilities must be finite and nonnegative')
        initial_total = fsum(initial_probabilities)
        if initial_total <= 0 or abs(initial_total - 1.0) > 1e-12:
            raise ValueError('initial probabilities must sum to one')
        self.initial_probabilities = initial_probabilities
        self.train_initial = bool(train_initial)

        groups: list[WeightGroup] = []
        self.initial_group_index: int | None = None
        if self.train_initial:
            positive = tuple(i for i, probability in enumerate(initial_probabilities)
                             if probability > 0.0)
            if not positive:
                raise ValueError('initial distribution has no positive state')
            groups.append(WeightGroup(
                name='initial_distribution',
                size=self.state_count,
                positive=positive,
                initial_logits=tuple(safe_log(initial_probabilities[i]) for i in positive),
            ))
            self.initial_group_index = 0

        # 电路参数表 → 方案组下标。
        self.op_group: dict[int, int] = {}
        for op_index, op in enumerate(program.operations):
            if isinstance(op, LeafOp):
                log_table = op.log_probabilities
                node_key = program.order[op_index]
                group = group_from_log_table(f'circuit:leaf:{node_key}', log_table)
            elif isinstance(op, MixtureOp):
                log_table = op.log_weights
                node_key = program.order[op_index]
                group = group_from_log_table(f'circuit:mixture:{node_key}', log_table)
            else:
                continue
            self.op_group[op_index] = len(groups)
            groups.append(group)

        if not groups:
            raise ValueError('circuit has no trainable probability tables')
        self.scheme = ParameterScheme(groups)
        # 固定（不训练）初始分布的对数表。
        self.fixed_initial_log_probs = tuple(map(safe_log, initial_probabilities))

    def _resolve_variable(self, explicit: str | None, role: str) -> str:
        if explicit is not None:
            if explicit not in self.program.variables:
                raise ValueError(f'unknown {role} state variable: {explicit}')
            return explicit
        exact_order = [name for name, variable in self.program.variables.items()
                       if tuple(variable.states) == self.state_names]
        if len(exact_order) == 1:
            return exact_order[0]
        same_set = [name for name, variable in self.program.variables.items()
                    if set(variable.states) == set(self.state_names)
                    and len(variable.states) == self.state_count]
        if len(same_set) == 1:
            return same_set[0]
        raise ValueError(
            f'cannot uniquely resolve the circuit {role} variable for state vocabulary '
            f'{self.state_names}; pass state_variable=... explicitly')

    def circuit_coord(self, variable_name: str, chain_coord: int) -> int:
        """链坐标（词表顺序）→ 电路变量自身状态坐标（按状态名映射）。"""
        state_name = self.state_names[chain_coord]
        return self.program.variables[variable_name].states.index(state_name)

    def initial_log_probs(self, logits: Sequence[float] | None):
        if self.train_initial:
            tables = self.scheme.log_prob_tables(logits if logits is not None
                                                 else self.scheme.initial_vector())
            return tables[0], tables
        vector = logits if logits is not None else self.scheme.initial_vector()
        return self.fixed_initial_log_probs, self.scheme.log_prob_tables(vector)

    def runtime_program(self, logits: Sequence[float] | None = None):
        """用 Logit 向量重建带当前概率表的只读执行计划。"""
        vector = tuple(logits) if logits is not None else self.scheme.initial_vector()
        if len(vector) != self.scheme.size:
            raise ValueError(f'expected {self.scheme.size} logits, got {len(vector)}')
        _, tables = self.initial_log_probs(vector)
        runtime_ops = list(self.program.operations)
        for op_index, group_index in self.op_group.items():
            op = runtime_ops[op_index]
            table = tables[group_index]
            if isinstance(op, LeafOp):
                runtime_ops[op_index] = replace(op, log_probabilities=table)
            elif isinstance(op, MixtureOp):
                runtime_ops[op_index] = replace(op, log_weights=table)
        return replace(self.program, operations=tuple(runtime_ops)), vector

    def build_cell_evidence(self, segment: Segment, entry_coord: int,
                            exit_coord: int) -> dict[str, Any]:
        evidence = dict(segment.readings)
        evidence[self.exit_variable] = self.circuit_coord(
            self.exit_variable, exit_coord)
        if self.entry_variable is not None:
            evidence[self.entry_variable] = self.circuit_coord(
                self.entry_variable, entry_coord)
        return evidence

    def evaluate(self, dataset: TrajectorySet | Mapping[str, Any] | Sequence[Any],
                 logits: Sequence[float] | None = None,
                 *, reduction: str = 'sum', numbering: str = 'auto'
                 ) -> TrajectoryEvaluation:
        if reduction not in ('sum', 'mean'):
            raise ValueError("reduction must be 'sum' or 'mean'")
        if isinstance(dataset, TrajectorySet):
            trajectories = dataset.trajectories
        else:
            trajectories = assemble_trajectories(dataset, numbering=numbering).trajectories

        runtime, vector = self.runtime_program(logits)
        log_pi, _ = self.initial_log_probs(vector)
        group_count = len(self.scheme.groups)
        group_grads = [[0.0] * group.size for group in self.scheme.groups]

        losses: dict[str, float] = {}
        sum_nll = 0.0
        for trajectory in trajectories:
            evidence = resolve_boundary_evidence(trajectory, self.state_names)
            q_matrix, cell_cache = self._segment_factors(
                runtime, trajectory, evidence)
            chain = forward_backward(q_matrix, log_pi, evidence=evidence)
            if chain is None:
                raise TrajectoryImpossibleError(
                    '所有合法工况解释的联合概率均为零（初始分布或某段因子含结构零/冲突读数）',
                    trajectory.trajectory_id,
                )
            loss = chain.nll
            losses[trajectory.trajectory_id] = loss
            sum_nll += loss

            self._accumulate_trajectory_gradients(
                runtime, trajectory, cell_cache, chain, group_grads)

        sum_gradients = self.scheme.logit_gradients(vector, group_grads)
        scale = 1.0 / len(trajectories) if reduction == 'mean' else 1.0
        nll = sum_nll * scale
        gradients = tuple(value * scale for value in sum_gradients)
        group_gradients = self.scheme.group_logit_gradients(vector, group_grads)
        if reduction == 'mean':
            group_gradients = {
                name: tuple(value * scale for value in values)
                for name, values in group_gradients.items()
            }
        return TrajectoryEvaluation(
            losses=losses,
            sum_nll=sum_nll,
            nll=nll,
            reduction=reduction,
            logits=vector,
            gradients=gradients,
            sum_gradients=tuple(sum_gradients),
            group_gradients=group_gradients,
            scheme=self.scheme,
            trajectory_count=len(trajectories),
        )

    def loss(self, dataset: TrajectorySet | Mapping[str, Any] | Sequence[Any],
             logits: Sequence[float] | None = None, *,
             reduction: str = 'sum', numbering: str = 'auto') -> float:
        """只返回全批 NLL（``sum`` 为逐轨迹损失之和，``mean`` 为轨迹平均）。"""
        return self.evaluate(dataset, logits, reduction=reduction,
                            numbering=numbering).nll

    def loss_and_grad(self, dataset: TrajectorySet | Mapping[str, Any] | Sequence[Any],
                      logits: Sequence[float] | None = None, *,
                      reduction: str = 'sum', numbering: str = 'auto'
                      ) -> tuple[float, tuple[float, ...], dict[str, float]]:
        """返回 ``(全批 NLL, 扁平 Logit 梯度, 逐轨迹损失字典)``。"""
        result = self.evaluate(dataset, logits, reduction=reduction,
                               numbering=numbering)
        return result.nll, result.gradients, dict(result.losses)

    def _allowed_coordinates(self, evidence: Sequence[int | None], boundary: int):
        known = evidence[boundary]
        if known is None:
            return range(self.state_count)
        return (known,)

    def _segment_factors(self, runtime, trajectory, evidence):
        """计算每条段的 SxS 对数因子，并缓存单元格前向记录供梯度反传。"""
        q_matrix: list[list[float]] = []
        cell_cache: list[list[tuple]] = []
        for position, segment in enumerate(trajectory.segments):
            entry_values = self._allowed_coordinates(evidence, position)
            exit_values = self._allowed_coordinates(evidence, position + 1)
            q = [[ZERO] * self.state_count for _ in range(self.state_count)]
            cache: list[tuple] = []
            for a in entry_values:
                for b in exit_values:
                    raw_evidence = self.build_cell_evidence(segment, a, b)
                    encoded = encode_cell_evidence(runtime, raw_evidence)
                    scores = forward(runtime, encoded)
                    full_log = scores[-1]
                    entry_encoded = None
                    entry_scores = None
                    cell_log = full_log
                    if self.conditional_entry:
                        entry_raw = {
                            self.entry_variable:
                                self.circuit_coord(self.entry_variable, a)}
                        entry_encoded = encode_cell_evidence(runtime, entry_raw)
                        entry_scores = forward(runtime, entry_encoded)
                        entry_log = entry_scores[-1]
                        if full_log == ZERO or entry_log == ZERO:
                            cell_log = ZERO
                        else:
                            cell_log = full_log - entry_log
                    q[a][b] = cell_log
                    cache.append((a, b, encoded, scores, entry_encoded, entry_scores))
            q_matrix.append(tuple(tuple(row) for row in q))
            cell_cache.append(cache)
        return tuple(q_matrix), tuple(cell_cache)

    def _accumulate_trajectory_gradients(
        self, runtime, trajectory, cell_cache, chain, group_grads,
    ) -> None:
        # 初始分布组：∂NLL/∂log pi_s = -gamma_0(s)。
        if self.initial_group_index is not None:
            initial_grad = group_grads[self.initial_group_index]
            for state, marginal in enumerate(chain.initial_marginals):
                initial_grad[state] += -marginal

        for position, cache in enumerate(cell_cache):
            edge = chain.edge_marginals[position]
            for a, b, encoded, scores, entry_encoded, entry_scores in cache:
                gamma = edge[a][b]
                if gamma == 0.0:
                    continue
                adjoint_full = self._table_adjoints(runtime, encoded, scores)
                adjoint_entry = None
                if self.conditional_entry and entry_scores is not None:
                    adjoint_entry = self._table_adjoints(
                        runtime, entry_encoded, entry_scores)
                weight = -gamma  # ∂NLL/∂log ψ = -γ
                for op_index, group_index in self.op_group.items():
                    target = group_grads[group_index]
                    full_row = adjoint_full[op_index]
                    entry_row = (adjoint_entry[op_index]
                                 if adjoint_entry is not None else None)
                    for option, value in enumerate(full_row):
                        derivative = value if entry_row is None else value - entry_row[option]
                        if derivative != 0.0:
                            target[option] += weight * derivative

    def _table_adjoints(self, runtime, encoded, scores) -> dict[int, tuple[float, ...]]:
        """一次条件前向对各参数表对数坐标的伴随量 ∂q/∂u_{op,option}。"""
        visits, branches = reverse(runtime, scores)
        adjoints: dict[int, tuple[float, ...]] = {}
        for op_index, op in enumerate(runtime.operations):
            if isinstance(op, LeafOp):
                state_distribution = posterior_states(op, encoded)
                mass = visits[op_index]
                adjoints[op_index] = tuple(mass * probability
                                          for probability in state_distribution)
            elif isinstance(op, MixtureOp):
                adjoints[op_index] = branches[op_index]
        return adjoints


def trajectory_loss_and_grad(
    program,
    payload: Any,
    state_names: Sequence[str],
    *,
    state_variable: str | None = None,
    entry_variable: str | None = None,
    initial_probabilities: Sequence[float] | None = None,
    logits: Sequence[float] | None = None,
    train_initial: bool = True,
    conditional_entry: bool = True,
    reduction: str = 'sum',
    numbering: str = 'auto',
) -> TrajectoryEvaluation:
    """一次性构造模型并计算逐轨迹损失、全批 NLL 与 Logit 梯度。"""
    model = CircuitFactorModel(
        program, state_names,
        state_variable=state_variable,
        entry_variable=entry_variable,
        initial_probabilities=initial_probabilities,
        train_initial=train_initial,
        conditional_entry=conditional_entry,
    )
    return model.evaluate(payload, logits, reduction=reduction, numbering=numbering)


# 更贴近题目措辞的别名。
evaluate_joint_trajectories = trajectory_loss_and_grad
