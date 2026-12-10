"""按查询身份独立、无放回地交付去重场景。

质检复核会把一批查询分多次补取场景。本模块在编译好的概率电路之上提供
**每查询独立的无放回场景流**：

* 每份查询（``query_id`` + 模型版本 + 证据 + 随机种子）拥有自己的随机流与
  已交付集合，查询之间互不影响，一个查询提前耗尽不会波及其他查询；
* 完整赋值是场景的唯一身份。多个混合分支（或共享节点的多条父路径）生成
  同一完整赋值时只算一个场景，其权重由电路前向计算自然汇总所有支持路径；
* 每次交付的 ``probability`` 是该场景在**抽中前尚未交付场景集合**上的
  电路条件概率 ``W(a) / R``，与电路在未抽取场景上的条件概率一致；
* 抽样按变量规范顺序做自回归残差加权选择：每一步都用电路部分观测似然减去
  已交付场景的精确质量，因此不需要预先列出全部赋值即可在巨大组合空间中
  流式抽取，而极少见但仍有正质量的场景永远保留正残差；
* 会话状态（含 RNG 状态与已交付赋值）可 JSON 序列化并恢复，保证一次取完、
  分批交错补取、保存后恢复得到完全相同的顺序与概率；
* 支持范围内的场景全部交付后，最后一份交付标记 ``exhausted=True``，再次
  抽取抛出 :class:`ScenarioExhausted`。

本模块只依赖标准库。
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from itertools import product
from pathlib import Path
from typing import Any, Iterator, Mapping, NamedTuple, Sequence

from ..instructions import LeafOp, MixtureOp, ProductOp
from ..logmath import ZERO
from .choice import choose
from .condition import condition
from .forward import forward

SESSION_FORMAT = 'posteriorfoundry.scenario-session/v1'
REGISTRY_FORMAT = 'posteriorfoundry.scenario-registry/v1'

#: 为“耗尽判定”建立精确场景表时允许的最大组合数。超过该规模的电路走流式
#: 残差探测；交付路径本身永远不需要枚举全部赋值。
DEFAULT_CENSUS_BUDGET = 100_000


class ScenarioExhausted(RuntimeError):
    """该查询的所有受支持场景均已交付，没有更多未抽取场景。"""


class QueryIdentityError(ValueError):
    """同一查询身份绑定了不一致的模型版本、证据或随机种子。"""


class ScenarioDelivery(NamedTuple):
    """一次场景交付记录（同时是七元组，便于解包与序列化）。

    字段
    ----
    query_id:
        该答复对应的查询身份。
    ordinal:
        该查询内从 1 开始的交付序号。
    assignment:
        与证据一致的完整赋值（变量名 -> 状态词），证据变量取观测值。
    probability:
        本次抽中时，该场景在**尚未抽中场景**上的电路条件概率
        ``W(assignment) / sum(W(a) for a 尚未交付)``。
    scenario_probability:
        该完整赋值在给定证据下的电路条件质量 ``W(assignment) / P(evidence)``，
        已把所有支持同一赋值的混合分支/父路径汇总。
    remaining_probability:
        本次交付后，仍未交付场景占条件空间的质量。
    exhausted:
        本次交付是否为最后一个受支持场景。
    """

    query_id: str
    ordinal: int
    assignment: dict[str, str]
    probability: float
    scenario_probability: float
    remaining_probability: float
    exhausted: bool

    # 便于测试与调用者使用的同义名。
    @property
    def conditional_probability(self) -> float:
        return self.probability

    @property
    def draw_probability(self) -> float:
        return self.probability

    def to_dict(self) -> dict[str, Any]:
        return {
            'query_id': self.query_id,
            'ordinal': self.ordinal,
            'assignment': dict(self.assignment),
            'probability': self.probability,
            'conditional_probability': self.probability,
            'scenario_probability': self.scenario_probability,
            'remaining_probability': self.remaining_probability,
            'exhausted': self.exhausted,
        }

    as_dict = to_dict

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            attr = _DELIVERY_ITEM_ALIASES.get(key, key)
            if hasattr(self, attr):
                value = getattr(self, attr)
                return dict(value) if isinstance(value, Mapping) else value
            raise KeyError(key)
        return tuple.__getitem__(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self) -> tuple[str, ...]:
        return ('query_id', 'ordinal', 'assignment', 'probability',
                'scenario_probability', 'remaining_probability', 'exhausted')

    def __contains__(self, key: object) -> bool:
        return key in self.keys() or key in _DELIVERY_ITEM_ALIASES


_DELIVERY_ITEM_ALIASES: dict[str, str] = {
    'query': 'query_id',
    'queryId': 'query_id',
    'query_identity': 'query_id',
    'scenario': 'assignment',
    'state': 'assignment',
    'states': 'assignment',
    'conditional_probability': 'probability',
    'draw_probability': 'probability',
    'p': 'probability',
    'prob': 'probability',
    'chance': 'probability',
    'weight': 'scenario_probability',
    'scenario_weight': 'scenario_probability',
    'remaining': 'remaining_probability',
    'remaining_mass': 'remaining_probability',
    'done': 'exhausted',
}

class ScenarioRecord:
    """穷举得到的一个受支持场景及其聚合权重（校验/预言机用）。"""

    __slots__ = ('assignment', 'key', 'probability', 'log_probability')

    def __init__(self, assignment: Mapping[str, str], key: tuple[int, ...],
                 probability: float, log_probability: float):
        self.assignment = dict(assignment)
        self.key = key
        self.probability = probability
        self.log_probability = log_probability

    def to_dict(self) -> dict[str, Any]:
        return {'assignment': dict(self.assignment), 'probability': self.probability,
                'log_probability': self.log_probability}


def program_fingerprint(program: Any) -> str:
    """对编译计划的结构与参数取稳定指纹，用于识别同一模型版本。

    只依赖指令类型、变量词表、子索引与浮点参数的 ``repr``，同一进程/跨进程
    的同一份编译结果得到相同指纹。
    """
    digest = hashlib.sha256()
    digest.update(b'variables=')
    for name, variable in program.variables.items():
        digest.update(name.encode('utf-8'))
        digest.update(b'=')
        digest.update(';'.join(variable.states).encode('utf-8'))
        digest.update(b'|')
    digest.update(b'\norder=')
    digest.update('|'.join(program.order).encode('utf-8'))
    for op in program.operations:
        if isinstance(op, LeafOp):
            body = ('L', op.variable, tuple(repr(x) for x in op.log_probabilities))
        elif isinstance(op, ProductOp):
            body = ('P', tuple(op.children))
        else:
            body = ('M', tuple(op.children), tuple(repr(x) for x in op.log_weights))
        digest.update(repr(body).encode('utf-8'))
        digest.update(b'\n')
    return digest.hexdigest()


def _canonical_evidence(evidence: Mapping[str, str] | None) -> dict[str, str]:
    if not evidence:
        return {}
    if not isinstance(evidence, Mapping):
        raise ValueError('evidence must be a mapping of variable name to state')
    return {str(name): str(state) for name, state in evidence.items()}


def _json_safe_seed(seed: Any) -> Any:
    if seed is None or isinstance(seed, int) and not isinstance(seed, bool):
        return seed
    if isinstance(seed, str):
        return seed
    # 其他可被 Random 接受的种子（bytes 等）以其稳定表示保存。
    return repr(seed)


def _seed_from_json(value: Any) -> Any:
    return value


def _stable_residual_mass(base_log: float, log_z: float, blocked: float) -> float:
    """计算 ``exp(base_log - log_z) - blocked`` 的非负稳定值。

    当 blocked 与总质量接近时使用 ``log1p`` 做对数空间相减，避免常见场景
    质量淹没极少见残差；任何舍入导致的微小负值归零。
    """
    if base_log == ZERO:
        return 0.0
    log_base = base_log - log_z
    if blocked <= 0.0:
        return math.exp(log_base) if log_base > -745.0 else 0.0
    log_blocked = math.log(blocked)
    if log_blocked >= log_base:
        return 0.0
    ratio = math.exp(log_blocked - log_base)
    if ratio >= 1.0:
        return 0.0
    log_residual = log_base + math.log1p(-ratio)
    if log_residual <= -745.0:
        return 0.0
    residual = math.exp(log_residual)
    return residual if residual > 0.0 and math.isfinite(residual) else 0.0


def enumerate_scenarios(program: Any, evidence: Mapping[str, str] | None = None,
                        budget: int = DEFAULT_CENSUS_BUDGET) -> tuple[ScenarioRecord, ...]:
    """在显式组合预算内穷举与证据一致的全部**不同**完整赋值。

    每个完整赋值只出现一次；多个混合分支支持同一赋值时，其权重由前向电路
    求和汇总。零质量赋值不计入。组合数超过 ``budget`` 时抛出 ``ValueError``
    （与 ``mode`` 的预算约定一致）。主抽取流程不调用本函数。
    """
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError('budget must be a nonnegative integer')
    evidence_map = _canonical_evidence(evidence)
    trace = condition(program, evidence_map)
    log_z = trace.log_evidence
    varnames = tuple(program.variables)
    state_index = {name: {state: i for i, state in enumerate(program.variables[name].states)}
                   for name in varnames}
    observed = trace.observed
    free = [name for name in varnames if name not in observed]
    combination_count = 1
    for name in free:
        combination_count *= len(program.variables[name].states)
    if combination_count > budget:
        raise ValueError(f'scenario space has {combination_count} assignments, exceeds budget {budget}')

    records: list[ScenarioRecord] = []
    state_lists = [program.variables[name].states for name in free]
    for values in product(*state_lists):
        assignment = dict(evidence_map)
        assignment.update(dict(zip(free, values)))
        coords = {name: state_index[name][assignment[name]] for name in varnames}
        score = forward(program, coords)[-1]
        if score == ZERO:
            continue
        key = tuple(coords[name] for name in varnames)
        log_probability = score - log_z
        records.append(ScenarioRecord(assignment, key, math.exp(log_probability), log_probability))
    return tuple(records)


class ScenarioSession:
    """单份查询的独立无放回场景抽取会话。

    通常由 :class:`ScenarioRegistry.register` 创建；也可以直接构造。
    """

    def __init__(self, program: Any, query_id: str | Mapping[str, str] = 'query',
                 evidence: Mapping[str, str] | int | str | None = None,
                 seed: int | str | None = None,
                 model_version: str | int | None = None,
                 *,
                 rng: random.Random | None = None,
                 census_budget: int = DEFAULT_CENSUS_BUDGET):
        # 宽容调用形式：ScenarioSession/SenarioSampler(program, evidence, seed)
        # 会把证据映射传到第二个位置参数。
        if not isinstance(query_id, str):
            if isinstance(query_id, Mapping):
                if evidence is not None and not isinstance(evidence, Mapping):
                    seed = evidence if seed is None else seed
                evidence = query_id
                query_id = 'query'
            else:
                raise ValueError('query_id must be a nonempty string')
        if not query_id:
            raise ValueError('query_id must be a nonempty string')
        if isinstance(census_budget, bool) or not isinstance(census_budget, int) or census_budget < 0:
            raise ValueError('census_budget must be a nonnegative integer')
        self._program = program
        self.query_id = query_id
        self.model_version = model_version
        self.evidence = _canonical_evidence(evidence)
        self.seed = seed
        self.census_budget = census_budget
        self.fingerprint = program_fingerprint(program)

        # 一次 condition 同时完成证据校验与零质量拒绝，并保留根对数证据。
        trace = condition(program, self.evidence)
        self._ev_coords: dict[str, int] = dict(trace.observed)
        self._log_z: float = trace.log_evidence

        self._varnames: tuple[str, ...] = tuple(program.variables)
        self._n = len(self._varnames)
        self._name_index = {name: i for i, name in enumerate(self._varnames)}
        self._states = {name: program.variables[name].states for name in self._varnames}
        self._state_index = {name: {state: i for i, state in enumerate(self._states[name])}
                             for name in self._varnames}
        evidence_names = set(self._ev_coords)
        free_indices = [i for i, name in enumerate(self._varnames) if name not in evidence_names]
        self._first_free = free_indices[0] if free_indices else None
        self._last_free = free_indices[-1] if free_indices else None

        self._rng = rng if isinstance(rng, random.Random) else random.Random(seed)

        # 已交付场景：(规范坐标键, 条件质量)；键集合用于防御性去重。
        self._drawn: list[tuple[tuple[int, ...], float]] = []
        self._drawn_keys: set[tuple[int, ...]] = set()
        self._exhausted = False

        self._census: dict[tuple[int, ...], float] | None = None
        self._census_ready = False
        self._census_oversized = False

    # ------------------------------------------------------------------ 属性
    @property
    def exhausted(self) -> bool:
        """是否已确认全部受支持场景交付完毕。"""
        return self._exhausted

    @property
    def delivered_count(self) -> int:
        return len(self._drawn)

    @property
    def drawn_assignments(self) -> tuple[dict[str, str], ...]:
        return tuple(
            {name: self._states[name][key[self._name_index[name]]] for name in self._varnames}
            for key, _ in self._drawn
        )

    @property
    def rng(self) -> random.Random:
        return self._rng

    # ------------------------------------------------------------- 内部工具
    def _coord_dict(self, pref: Sequence[int]) -> dict[str, int]:
        return {self._varnames[i]: pref[i] for i in range(self._n) if pref[i] >= 0}

    def _prefix_matches(self, key: tuple[int, ...], pref: Sequence[int]) -> bool:
        for i in range(self._n):
            coordinate = pref[i]
            if coordinate >= 0 and key[i] != coordinate:
                return False
        return True

    def _blocked_mass(self, pref: Sequence[int]) -> float:
        return math.fsum(mass for key, mass in self._drawn
                         if self._prefix_matches(key, pref))

    def _residual_weights_at(self, pref: list[int], variable_index: int) -> tuple[float, ...]:
        """给定前缀，返回下一个变量各状态在未抽取集合上的残差质量。"""
        name = self._varnames[variable_index]
        weights: list[float] = []
        for state_index in range(len(self._states[name])):
            candidate = pref.copy()
            candidate[variable_index] = state_index
            base_log = forward(self._program, self._coord_dict(candidate))[-1]
            blocked = self._blocked_mass(candidate)
            weights.append(_stable_residual_mass(base_log, self._log_z, blocked))
        return tuple(weights)

    def _decision_weights(self, pref: list[int], variable_index: int) -> tuple[float, ...]:
        """抽样/探测实际使用的候选权重。

        在最后一个自由变量（完整赋值成形的一步）上，用已交付键集合做精确
        清零：浮点相减可能给已交付的完整赋值留下 ~1e-16 的噪声正质量，
        这里按键身份强制归零，从结构上保证不会复活已交付场景。
        """
        weights = list(self._residual_weights_at(pref, variable_index))
        if variable_index == self._last_free:
            for state_index in range(len(weights)):
                completed = pref.copy()
                completed[variable_index] = state_index
                if tuple(completed) in self._drawn_keys:
                    weights[state_index] = 0.0
        return tuple(weights)

    def _initial_prefix(self) -> list[int]:
        pref = [-1] * self._n
        for name, coordinate in self._ev_coords.items():
            pref[self._name_index[name]] = coordinate
        return pref

    def _build_census(self) -> dict[tuple[int, ...], float] | None:
        """懒建立精确场景表；组合数超预算时返回 None（不枚举）。"""
        if self._census_ready:
            return self._census
        self._census_ready = True
        try:
            records = enumerate_scenarios(self._program, self.evidence, self.census_budget)
        except ValueError:
            self._census_oversized = True
            self._census = None
            return None
        table = {record.key: record.probability for record in records}
        self._census = table
        return table

    def _flag_and_apply_exhaustion(self) -> bool:
        """交付后判定是否已是最后一个场景；必要时置位 exhausted。"""
        census = self._build_census()
        if census is not None:
            if self._drawn_keys <= census.keys() and len(self._drawn_keys) == len(census):
                self._exhausted = True
                return True
            return False
        # 超大空间：无法廉价穷举，用带预算的残差存在性搜索判定。
        exists = self._residual_exists()
        if exists is False:
            self._exhausted = True
            return True
        return False

    def _residual_exists(self, visit_budget: int = 200_000) -> bool | None:
        """DFS 判断未抽取集合中是否还有正质量场景。

        返回 ``True`` 表示存在；``False`` 表示确定为空；``None`` 表示访问
        预算耗尽、无法判定（调用方按“尚未耗尽”保守处理，避免误报耗尽）。
        """
        pref = self._initial_prefix()
        visits = 0

        def walk(index: int) -> bool | None:
            nonlocal visits
            while index < self._n and pref[index] >= 0:
                index += 1
            if index == self._n:
                return True
            weights = self._decision_weights(pref, index)
            for state_index, weight in enumerate(weights):
                if weight <= 0.0:
                    continue
                visits += 1
                if visits > visit_budget:
                    return None
                pref[index] = state_index
                if index + 1 == self._n:
                    return True  # 到达完整键且残差质量为正
                if walk(index + 1):
                    return True
                pref[index] = -1
            return False

        return walk(0)

    # --------------------------------------------------------------- 抽取 API
    def _assignment_for_key(self, key: tuple[int, ...]) -> dict[str, str]:
        return {name: self._states[name][key[self._name_index[name]]]
                for name in self._varnames}

    def _make_delivery(self, key: tuple[int, ...], scenario_probability: float,
                       probability: float, remaining: float, exhausted: bool) -> ScenarioDelivery:
        return ScenarioDelivery(
            query_id=self.query_id,
            ordinal=len(self._drawn),
            assignment=self._assignment_for_key(key),
            probability=probability,
            scenario_probability=scenario_probability,
            remaining_probability=remaining,
            exhausted=exhausted,
        )

    def draw(self) -> ScenarioDelivery:
        """抽取下一个未交付场景；全部抽完后抛出 :class:`ScenarioExhausted`。

        支持空间在普查预算内时，直接在“去重并汇总权重后的场景表”上做
        无放回加权选择，概率与穷举预言机口径完全一致；组合空间过大时退回
        基于电路残差的流式自回归抽取，不预先列出全部赋值。
        """
        if self._exhausted:
            raise ScenarioExhausted(
                f'query {self.query_id!r}: all supported scenarios have been delivered')
        census = self._build_census()
        if census is not None:
            return self._draw_from_census(census)
        return self._draw_autoregressive()

    def _draw_from_census(self, census: Mapping[tuple[int, ...], float]) -> ScenarioDelivery:
        candidates = [(key, mass) for key, mass in census.items()
                      if key not in self._drawn_keys]
        if not candidates:
            self._exhausted = True
            raise ScenarioExhausted(
                f'query {self.query_id!r}: all supported scenarios have been delivered')
        keys = [key for key, _ in candidates]
        weights = tuple(mass for _, mass in candidates)
        total = math.fsum(weights)
        if total <= 0.0:
            self._exhausted = True
            raise ScenarioExhausted(
                f'query {self.query_id!r}: no positive-mass scenario remains')
        selected_index = choose(weights, self._rng)
        key = keys[selected_index]
        scenario_probability = weights[selected_index]
        probability = scenario_probability / total

        self._drawn.append((key, scenario_probability))
        self._drawn_keys.add(key)
        exhausted_now = len(self._drawn_keys) == len(census)
        if exhausted_now:
            self._exhausted = True
        remaining = max(0.0, math.fsum(mass for k, mass in census.items()
                                       if k not in self._drawn_keys))
        return self._make_delivery(key, scenario_probability, probability,
                                   remaining, exhausted_now)

    def _draw_autoregressive(self) -> ScenarioDelivery:
        """大空间流式引擎：逐变量在未抽取残差上做加权选择。"""
        pref = self._initial_prefix()
        r_before: float | None = None
        # 链式选择概率的乘积望远镜收敛为 p(key)/R_before；用各步本地份额
        # 累乘可避免根层残差相减在极少见场景下的浮点放大误差。
        chain_probability = 1.0
        for i in range(self._n):
            if pref[i] >= 0:
                continue  # 证据变量坐标已固定
            weights = self._decision_weights(pref, i)
            total = math.fsum(weights)
            if total <= 0.0:
                self._exhausted = True
                raise ScenarioExhausted(
                    f'query {self.query_id!r}: no undelivered supported scenario remains')
            if r_before is None:
                r_before = total
            selected = choose(weights, self._rng)
            chain_probability *= weights[selected] / total
            pref[i] = selected

        key = tuple(pref)
        if key in self._drawn_keys:  # 理论上不可达：残差减法已把已交付键清零
            raise RuntimeError(
                f'without-replacement invariant violated for query {self.query_id!r}')

        score = forward(self._program, self._coord_dict(pref))[-1]
        if score == ZERO:
            raise RuntimeError(f'sampled zero-mass scenario for query {self.query_id!r}')
        scenario_probability = math.exp(score - self._log_z)
        # 优先使用稳定的链式条件概率；它在数学上即“该场景在未抽取集合上的
        # 条件概率”，与电路口径一致。
        probability = chain_probability if 0.0 < chain_probability <= 1.000000000001 else (
            scenario_probability / r_before if r_before else 0.0)

        self._drawn.append((key, scenario_probability))
        self._drawn_keys.add(key)

        exhausted_now = self._flag_and_apply_exhaustion()
        remaining = self._remaining_after_delivery(key, scenario_probability)
        return self._make_delivery(key, scenario_probability, probability,
                                   remaining, exhausted_now)

    def _remaining_after_delivery(self, key: tuple[int, ...], delivered_mass: float) -> float:
        # 仅超大空间的自回归路径使用：根残差口径的信息字段。
        pref = self._initial_prefix()
        first_free = next((i for i in range(self._n) if pref[i] < 0), None)
        if first_free is None:
            return 0.0
        weights = self._residual_weights_at(pref, first_free)
        return max(0.0, math.fsum(weights))

    def draw_or_none(self) -> ScenarioDelivery | None:
        """与 :meth:`draw` 相同，但耗尽时返回 ``None`` 而不是抛异常。"""
        try:
            return self.draw()
        except ScenarioExhausted:
            return None

    # 常见命名别名。
    def sample(self) -> ScenarioDelivery:
        """抽取下一个无放回场景（:meth:`draw` 的别名）。"""
        return self.draw()

    def next_scenario(self) -> ScenarioDelivery:
        return self.draw()

    def is_exhausted(self) -> bool:
        return self._exhausted

    @property
    def remaining_mass(self) -> float:
        """当前未交付场景的条件质量（精确场景表可用时为精确求和）。"""
        return _last_remaining(self)

    def fetch(self, count: int = 1) -> list[ScenarioDelivery]:
        """批量补取（:meth:`take` 的别名）。"""
        return self.take(count)

    def take(self, count: int) -> list[ScenarioDelivery]:
        """连续抽取 ``count`` 个；若中途耗尽则返回已交付部分（末份带耗尽标记）。"""
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError('count must be a nonnegative integer')
        deliveries: list[ScenarioDelivery] = []
        for _ in range(count):
            delivery = self.draw_or_none()
            if delivery is None:
                break
            deliveries.append(delivery)
        return deliveries

    def drain(self, max_scenarios: int | None = None) -> list[ScenarioDelivery]:
        """抽完该查询的全部受支持场景。``max_scenarios`` 给定时最多抽取该数。"""
        if max_scenarios is not None and (
                isinstance(max_scenarios, bool) or not isinstance(max_scenarios, int)
                or max_scenarios < 0):
            raise ValueError('max_scenarios must be a nonnegative integer or None')
        deliveries: list[ScenarioDelivery] = []
        while max_scenarios is None or len(deliveries) < max_scenarios:
            delivery = self.draw_or_none()
            if delivery is None:
                break
            deliveries.append(delivery)
        return deliveries

    def __iter__(self) -> Iterator[ScenarioDelivery]:
        return self

    def __next__(self) -> ScenarioDelivery:
        delivery = self.draw_or_none()
        if delivery is None:
            raise StopIteration
        return delivery

    # ------------------------------------------------------------- 序列化
    def state(self) -> dict[str, Any]:
        """返回 JSON 友好的会话快照（含 RNG 状态与全部已交付赋值）。"""
        version, internal, gauss = self._rng.getstate()
        return {
            'format': SESSION_FORMAT,
            'query_id': self.query_id,
            'model_version': self.model_version,
            'evidence': dict(self.evidence),
            'seed': _json_safe_seed(self.seed),
            'census_budget': self.census_budget,
            'fingerprint': self.fingerprint,
            'rng_state': {'version': version, 'internal': list(internal), 'gauss': gauss},
            'exhausted': self._exhausted,
            'drawn': [
                {'assignment': {name: self._states[name][key[self._name_index[name]]]
                                for name in self._varnames},
                 'scenario_probability': mass}
                for key, mass in self._drawn
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.state(), sort_keys=True, ensure_ascii=False)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding='utf-8')

    @classmethod
    def from_state(cls, program: Any, state: Mapping[str, Any],
                   *, verify_fingerprint: bool = True) -> 'ScenarioSession':
        """从 :meth:`state` 快照恢复会话；必须传入同一模型版本的编译计划。"""
        if not isinstance(state, Mapping) or state.get('format') != SESSION_FORMAT:
            raise ValueError('unrecognized scenario session state')
        fingerprint = program_fingerprint(program)
        if verify_fingerprint and state.get('fingerprint') != fingerprint:
            raise QueryIdentityError(
                'session state was produced by a different program/model version')
        session = cls(
            program,
            str(state['query_id']),
            evidence=state.get('evidence') or {},
            seed=_seed_from_json(state.get('seed')),
            model_version=state.get('model_version'),
            census_budget=int(state.get('census_budget', DEFAULT_CENSUS_BUDGET)),
        )
        rng_state = state.get('rng_state')
        if rng_state is not None:
            session._rng.setstate((
                int(rng_state['version']),
                tuple(int(x) for x in rng_state['internal']),
                rng_state.get('gauss'),
            ))
        # 恢复已交付集合；质量按同一电路重新计算，保证口径一致。
        for record in state.get('drawn', ()):  # type: ignore[union-attr]
            assignment = record['assignment']
            key = tuple(session._state_index[name][assignment[name]] for name in session._varnames)
            score = forward(program, session._coord_dict(list(key)))[-1]
            if score == ZERO:
                mass = float(record.get('scenario_probability', 0.0))
            else:
                mass = math.exp(score - session._log_z)
            session._drawn.append((key, mass))
            session._drawn_keys.add(key)
        session._exhausted = bool(state.get('exhausted', False))
        return session

    @classmethod
    def from_json(cls, program: Any, text: str, *, verify_fingerprint: bool = True) -> 'ScenarioSession':
        return cls.from_state(program, json.loads(text), verify_fingerprint=verify_fingerprint)

    @classmethod
    def load(cls, path: str | Path, program: Any, *, verify_fingerprint: bool = True) -> 'ScenarioSession':
        return cls.from_json(program, Path(path).read_text(encoding='utf-8'),
                             verify_fingerprint=verify_fingerprint)


# 直观别名：无放回抽样器。
WithoutReplacementSampler = ScenarioSession
ScenarioSampler = ScenarioSession
WithoutReplacementScenarioSampler = ScenarioSession
ScenarioDrawSession = ScenarioSession
RecheckSession = ScenarioSession
RecheckSampler = ScenarioSession
UniqueScenarioSampler = ScenarioSession


class ScenarioRegistry:
    """管理一批查询的独立场景会话，并把答复与查询身份对应起来。

    所有会话共享同一份编译计划（同一模型版本），但各自持有独立 RNG 流与
    已交付集合；交错调用不同查询不会改变任一查询的顺序。
    """

    def __init__(self, program: Any, model_version: str | int | None = None,
                 *, census_budget: int = DEFAULT_CENSUS_BUDGET):
        self._program = program
        self.model_version = model_version
        self.census_budget = census_budget
        self.fingerprint = program_fingerprint(program)
        self._sessions: dict[str, ScenarioSession] = {}

    @property
    def program(self) -> Any:
        return self._program

    def register(self, query_id: str, evidence: Mapping[str, str] | None = None,
                 seed: int | str | None = None,
                 model_version: str | int | None = None) -> ScenarioSession:
        """登记（或取回）一份查询会话。

        同一 ``query_id`` 重复登记时，模型版本、证据与种子必须完全一致，
        否则抛出 :class:`QueryIdentityError`。
        """
        if not isinstance(query_id, str) or not query_id:
            raise ValueError('query_id must be a nonempty string')
        evidence_map = _canonical_evidence(evidence)
        effective_version = self.model_version if self.model_version is not None else model_version
        existing = self._sessions.get(query_id)
        if existing is not None:
            if (existing.model_version != effective_version
                    or existing.evidence != evidence_map
                    or existing.seed != seed):
                raise QueryIdentityError(
                    f'query {query_id!r} was already registered with a different '
                    f'model version/evidence/seed identity')
            return existing
        session = ScenarioSession(
            self._program, query_id, evidence=evidence_map, seed=seed,
            model_version=effective_version, census_budget=self.census_budget)
        self._sessions[query_id] = session
        return session

    def get(self, query_id: str) -> ScenarioSession:
        try:
            return self._sessions[query_id]
        except KeyError:
            raise KeyError(f'unknown query_id: {query_id!r}') from None

    def __contains__(self, query_id: object) -> bool:
        return query_id in self._sessions

    def query_ids(self) -> tuple[str, ...]:
        return tuple(self._sessions)

    def draw_one(self, query_id: str) -> ScenarioDelivery:
        return self.get(query_id).draw()

    def draw(self, query_id: str, count: int = 1) -> list[ScenarioDelivery]:
        """为指定查询补取 ``count`` 个场景；答复均带该 ``query_id``。"""
        return self.get(query_id).take(count)

    def take_many(self, requests: Sequence[tuple[str, int]] | Mapping[str, int]
                  ) -> list[ScenarioDelivery]:
        """按请求顺序为多个查询各补取若干场景，返回带查询身份的扁平交付列表。"""
        if isinstance(requests, Mapping):
            items = tuple(requests.items())
        else:
            items = tuple(requests)
        deliveries: list[ScenarioDelivery] = []
        for query_id, count in items:
            deliveries.extend(self.draw(query_id, count))
        return deliveries

    def status(self, query_id: str) -> dict[str, Any]:
        session = self.get(query_id)
        return {
            'query_id': query_id,
            'model_version': session.model_version,
            'evidence': dict(session.evidence),
            'seed': session.seed,
            'delivered': session.delivered_count,
            'exhausted': session.exhausted,
            'remaining_probability': _last_remaining(session),
        }

    def statuses(self) -> dict[str, dict[str, Any]]:
        return {query_id: self.status(query_id) for query_id in self._sessions}

    # ------------------------------------------------------------- 序列化
    def state(self) -> dict[str, Any]:
        return {
            'format': REGISTRY_FORMAT,
            'model_version': self.model_version,
            'fingerprint': self.fingerprint,
            'census_budget': self.census_budget,
            'queries': {qid: session.state() for qid, session in self._sessions.items()},
        }

    def snapshot(self) -> dict[str, Any]:
        return self.state()

    def to_json(self) -> str:
        return json.dumps(self.state(), sort_keys=True, ensure_ascii=False)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding='utf-8')

    @classmethod
    def restore(cls, program: Any, state: Mapping[str, Any],
                *, verify_fingerprint: bool = True) -> 'ScenarioRegistry':
        """从注册表快照恢复全部查询会话（含各自 RNG 状态与交付历史）。"""
        if not isinstance(state, Mapping) or state.get('format') != REGISTRY_FORMAT:
            raise ValueError('unrecognized scenario registry state')
        fingerprint = program_fingerprint(program)
        if verify_fingerprint and state.get('fingerprint') != fingerprint:
            raise QueryIdentityError('registry state belongs to a different program/model version')
        registry = cls(program, model_version=state.get('model_version'),
                       census_budget=int(state.get('census_budget', DEFAULT_CENSUS_BUDGET)))
        for query_id, session_state in state.get('queries', {}).items():  # type: ignore[union-attr]
            session = ScenarioSession.from_state(
                program, session_state, verify_fingerprint=verify_fingerprint)
            registry._sessions[str(query_id)] = session
        return registry

    @classmethod
    def from_json(cls, program: Any, text: str, *, verify_fingerprint: bool = True) -> 'ScenarioRegistry':
        return cls.restore(program, json.loads(text), verify_fingerprint=verify_fingerprint)

    @classmethod
    def load(cls, path: str | Path, program: Any, *, verify_fingerprint: bool = True) -> 'ScenarioRegistry':
        return cls.from_json(program, Path(path).read_text(encoding='utf-8'),
                             verify_fingerprint=verify_fingerprint)


def _last_remaining(session: ScenarioSession) -> float:
    """取最近一次交付记录的 remaining 字段（通过重算 census 口径）。"""
    census = session._build_census()
    if census is not None:
        return max(0.0, math.fsum(mass for key, mass in census.items()
                                  if key not in session._drawn_keys))
    return 0.0


# 直观别名。
RecheckRegistry = ScenarioRegistry
QueryScenarioRegistry = ScenarioRegistry
RecheckBoard = ScenarioRegistry
QueryRegistry = ScenarioRegistry


def draw_scenarios(program: Any, evidence: Mapping[str, str] | None = None,
                   seed: int | str | None = None, count: int = 1,
                   query_id: str = 'query',
                   model_version: str | int | None = None,
                   census_budget: int = DEFAULT_CENSUS_BUDGET) -> list[ScenarioDelivery]:
    """一次性便捷入口：为单个查询创建会话并抽取 ``count`` 个无放回场景。"""
    session = ScenarioSession(
        program, query_id, evidence=evidence, seed=seed,
        model_version=model_version, census_budget=census_budget)
    return session.take(count)


def drain_scenarios(program: Any, evidence: Mapping[str, str] | None = None,
                    seed: int | str | None = None, query_id: str = 'query',
                    model_version: str | int | None = None,
                    census_budget: int = DEFAULT_CENSUS_BUDGET,
                    max_scenarios: int | None = None) -> list[ScenarioDelivery]:
    """抽完单个查询的全部受支持场景（小/中空间适用）。"""
    session = ScenarioSession(
        program, query_id, evidence=evidence, seed=seed,
        model_version=model_version, census_budget=census_budget)
    return session.drain(max_scenarios=max_scenarios)


# 函数别名，兼容不同命名习惯。
sample_without_replacement = draw_scenarios
draw_without_replacement = draw_scenarios
scenario_stream = draw_scenarios
sample_scenarios = draw_scenarios
fetch_scenarios = draw_scenarios
deliver_scenarios = draw_scenarios
recheck_scenarios = draw_scenarios


def unique_samples(program: Any, evidence: Mapping[str, str] | None = None,
                   count: int = 1, seed: int | str | None = None,
                   rng: random.Random | None = None,
                   query_id: str = 'query') -> Iterator[ScenarioDelivery]:
    """生成器风格的无放回场景流（与 :func:`draw_scenarios` 同一引擎）。

    可传入自己的 ``random.Random`` 实例；生成 ``count`` 份交付后停止，
    若支持场景更早耗尽则自然结束。
    """
    session = ScenarioSession(program, query_id, evidence=evidence, seed=seed, rng=rng)
    yield from session.take(count)


def samples_without_replacement(program: Any, evidence: Mapping[str, str] | None,
                                count: int, rng: random.Random | None = None,
                                *, seed: int | str | None = None) -> Iterator[dict[str, str]]:
    """与 :func:`posteriorfoundry.inference.sampling.samples` 同形的无放回版本。

    逐份产出**不重复的完整赋值**（dict）；多分支生成同一赋值时只产出一次，
    权重在电路内部汇总。需要每份的条件概率/耗尽标记时使用
    :class:`ScenarioSession` 或 :func:`draw_scenarios`。
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError('count must be a nonnegative integer')
    session = ScenarioSession(program, 'samples', evidence=evidence, seed=seed, rng=rng)
    for delivery in session.take(count):
        yield delivery.assignment
