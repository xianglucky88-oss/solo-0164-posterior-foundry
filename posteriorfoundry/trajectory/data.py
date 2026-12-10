"""按设备轨迹身份组织各站分段记录，并完成顺序与完整性校验。

数据可以来自任意分站划分：

* 扁平的分段记录列表（``Segment`` 或映射）；
* ``{站号: [分段记录, ...]}`` 的分站映射；
* :class:`StationShard` / :class:`Station` 分片；
* ``{轨迹号: {"declared_count": n, "segments": [...]}}`` 的轨迹映射。

顺序只由每条轨迹的连续段号与声明段数决定，与记录到达顺序、分站划分无关。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    'TrajectoryError', 'TrajectoryOrderError', 'DuplicateSegmentError',
    'MissingSegmentError', 'DeclaredCountMismatchError',
    'TrajectoryImpossibleError', 'HandoverConflictError',
    'Segment', 'StationShard', 'Station', 'Trajectory', 'TrajectorySet',
    'assemble_trajectories', 'assemble', 'iter_segments',
    'SEGMENT_ID_KEYS', 'SEGMENT_NUMBER_KEYS', 'DECLARED_COUNT_KEYS',
    'STATION_KEYS', 'READINGS_KEYS', 'ENTRY_STATE_KEYS', 'EXIT_STATE_KEYS',
    'HANDOVER_KEYS', 'INITIAL_STATE_KEYS',
]


# 各字段允许的键名（英文为主，兼顾题目中的中文说法与常见别名）。
SEGMENT_ID_KEYS = (
    'trajectory_id', 'traj_id', 'trajectory', 'device_id', 'device', 'tid',
    'track_id', 'route_id', '轨迹身份', '轨迹号', '轨迹id', '轨迹', '设备号',
)
SEGMENT_NUMBER_KEYS = (
    'segment_number', 'segment_index', 'segment_no', 'segment_sequence',
    'segment_order', 'segment', 'index', 'seq', 'sequence', 'order', 'position',
    'part', 'step', '段号', '连续段号', '分段号', '段序号',
)
DECLARED_COUNT_KEYS = (
    'declared_count', 'declared_segments', 'declared_total', 'segment_count',
    'expected_count', 'expected_segments', 'total_segments', 'n_segments',
    'num_segments', 'count', '段数', '声明段数', '声明段数', '分段数', '总段数',
)
STATION_KEYS = (
    'station', 'station_id', 'station_name', 'station_code', 'site',
    'workstation', 'plant', 'station_name_cn', '站', '分站', '站点', '工位',
    'station_name',
)
READINGS_KEYS = (
    'readings', 'reading', 'raw_readings', 'observations', 'observation',
    'evidence', 'values', 'payload', 'data', 'metrics', 'signals',
    '读数', '原始读数', '观测', '观测值', '采集值',
)
ENTRY_STATE_KEYS = (
    'entry_state', 'entry', 'in_state', 'input_state', 'start_state',
    'from_state', 'enter_state', 'entering_state', 'entry_handover',
    '进入工况', '进入状态', '入口工况', '起始工况',
)
EXIT_STATE_KEYS = (
    'exit_state', 'exit', 'out_state', 'output_state', 'end_state',
    'to_state', 'leave_state', 'leaving_state', 'departure_state',
    'exit_handover', 'out_handover', '离开工况', '离开状态', '出口工况',
    '结束工况',
)
HANDOVER_KEYS = (
    'handover', 'handover_state', 'handover_state_id', 'handover_status',
    'boundary_state', 'boundary', 'next_state', 'successor_state',
    '交接工况', '交接状态', '交接点工况',
)
INITIAL_STATE_KEYS = (
    'initial_state', 'init_state', 'initial', 'start_state', 'initial_mode',
    '初始工况', '初始状态', '起始状态', '初始分布状态',
)


class TrajectoryError(ValueError):
    """轨迹数据或轨迹解释层面的错误基类。"""

    def __init__(self, message: str, trajectory_id: Any = None):
        self.trajectory_id = trajectory_id
        if trajectory_id is not None and str(trajectory_id) not in message:
            message = f"[轨迹 {trajectory_id!r}] {message}"
        super().__init__(message)


class TrajectoryOrderError(TrajectoryError):
    """段号顺序 / 完整性错误。"""


class DuplicateSegmentError(TrajectoryOrderError):
    """同一条轨迹内出现重复连续段号。"""

    def __init__(self, trajectory_id: Any, numbers: Sequence[Any]):
        self.numbers = tuple(numbers)
        super().__init__(
            f'重复段号 {tuple(numbers)}：每条轨迹的连续段号必须唯一',
            trajectory_id,
        )


class MissingSegmentError(TrajectoryOrderError):
    """声明段数对应的连续区间内存在缺段或越界段号。"""

    def __init__(self, trajectory_id: Any, declared: int,
                 missing: Sequence[Any], unexpected: Sequence[Any] = ()):
        self.declared_count = declared
        self.missing = tuple(missing)
        self.unexpected = tuple(unexpected)
        details = []
        if missing:
            details.append(f'缺少段号 {tuple(missing)}')
        if unexpected:
            details.append(f'存在超出声明区间的段号 {tuple(unexpected)}')
        super().__init__(
            f'声明 {declared} 段，但段号不连续：{"；".join(details)}',
            trajectory_id,
        )


class DeclaredCountMismatchError(TrajectoryOrderError):
    """同一条轨迹的各分段记录声明了不同的段数。"""

    def __init__(self, trajectory_id: Any, counts: Sequence[int]):
        self.declared_counts = tuple(sorted(set(counts)))
        super().__init__(
            f'各段声明的段数不一致：{self.declared_counts}', trajectory_id,
        )


class HandoverConflictError(TrajectoryError):
    """相邻段在同一交接点记录了互不相同的已知工况。"""

    def __init__(self, trajectory_id: Any, boundary: int, values: Sequence[Any]):
        self.boundary = boundary
        self.values = tuple(values)
        super().__init__(
            f'交接点 {boundary} 上的已知工况互相冲突：{tuple(values)}',
            trajectory_id,
        )


class TrajectoryImpossibleError(TrajectoryError):
    """结构合法的轨迹在当前模型下不存在任何相容的工况解释。"""


@dataclass(frozen=True)
class Segment:
    """一条分段记录：原始读数留在其所属站，段号在轨迹内连续。"""

    trajectory_id: Any
    segment_number: int
    declared_count: int
    readings: Mapping[str, Any] = field(default_factory=dict)
    station: Any = None
    entry_state: Any = None
    exit_state: Any = None

    def __post_init__(self):
        if self.trajectory_id is None or (
                isinstance(self.trajectory_id, str) and not self.trajectory_id):
            raise ValueError('trajectory_id must be a nonempty identity')
        if isinstance(self.segment_number, bool) or not isinstance(self.segment_number, int):
            raise ValueError('segment_number must be an integer')
        if isinstance(self.declared_count, bool) or not isinstance(self.declared_count, int):
            raise ValueError('declared_count must be an integer')
        if self.declared_count < 1:
            raise ValueError('declared_count must be positive')
        if not isinstance(self.readings, Mapping):
            raise ValueError('readings must be a mapping of circuit evidence')
        object.__setattr__(self, 'readings', MappingProxyType(dict(self.readings)))

    @property
    def handover_state(self) -> Any:
        """该段交给下一段的交接工况（优先显式离开工况）。"""
        return self.exit_state


@dataclass(frozen=True)
class StationShard:
    """一个站持有的原始分段分片；读数不离开本站语义边界。"""

    station: str
    segments: tuple[Segment, ...]

    def __post_init__(self):
        object.__setattr__(self, 'segments', tuple(self.segments))

    @classmethod
    def from_mapping(cls, station: str, records: Sequence[Any]) -> 'StationShard':
        return cls(station, tuple(_coerce_segment(record, station) for record in records))


# 更短的别名。
Station = StationShard


@dataclass(frozen=True)
class Trajectory:
    """按连续段号排好序的一条轨迹及其 N+1 个交接点的原始证据。"""

    trajectory_id: Any
    declared_count: int
    segments: tuple[Segment, ...]
    boundary_evidence: tuple[tuple[Any, ...], ...]

    def __post_init__(self):
        object.__setattr__(self, 'segments', tuple(self.segments))
        object.__setattr__(
            self, 'boundary_evidence',
            tuple(tuple(values) for values in self.boundary_evidence),
        )

    def __len__(self) -> int:
        return len(self.segments)

    @property
    def station_ids(self) -> tuple[str | None, ...]:
        return tuple(segment.station for segment in self.segments)


@dataclass(frozen=True)
class TrajectorySet:
    """校验并排序后的全部轨迹；遍历顺序为轨迹身份的规范顺序。"""

    trajectories: tuple[Trajectory, ...]
    stations: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, 'trajectories', tuple(self.trajectories))
        object.__setattr__(self, 'stations', tuple(self.stations))
        ids = [item.trajectory_id for item in self.trajectories]
        if len(ids) != len(set(ids)):
            raise ValueError('duplicate trajectory ids in assembled set')

    def __len__(self) -> int:
        return len(self.trajectories)

    def __iter__(self):
        return iter(self.trajectories)

    def by_id(self) -> dict[str, Trajectory]:
        return {item.trajectory_id: item for item in self.trajectories}

    def segments(self) -> tuple[Segment, ...]:
        return tuple(segment for traj in self.trajectories for segment in traj.segments)

    def partition_by_station(self) -> dict[str | None, tuple[Segment, ...]]:
        result: dict[str | None, list[Segment]] = {}
        for segment in self.segments():
            result.setdefault(segment.station, []).append(segment)
        return {station: tuple(items) for station, items in result.items()}


def _pick(record: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]
    return None


def _coerce_segment(record: Any, default_station: str | None = None) -> Segment:
    if isinstance(record, Segment):
        if record.station is None and default_station is not None:
            return replace(record, station=str(default_station))
        return record
    if isinstance(record, StationShard):
        # 展开分片时由调用方处理；这里取第一条无意义，故明确拒绝。
        raise TypeError('StationShard must be expanded before coercing a segment')
    if not isinstance(record, Mapping):
        raise TypeError(f'unsupported segment record: {type(record).__name__}')
    trajectory_id = _pick(record, SEGMENT_ID_KEYS)
    if trajectory_id is None:
        raise ValueError('segment record is missing trajectory identity '
                         f'(accepted keys: {SEGMENT_ID_KEYS[:4]} ...)')
    number = _pick(record, SEGMENT_NUMBER_KEYS)
    if number is None:
        raise TrajectoryOrderError(
            f'轨迹 {trajectory_id!r} 存在缺少连续段号的分段记录', trajectory_id)
    declared = _pick(record, DECLARED_COUNT_KEYS)
    if declared is None:
        raise TrajectoryOrderError(
            f'轨迹 {trajectory_id!r} 段号 {number!r} 的记录缺少声明段数', trajectory_id)
    readings = _pick(record, READINGS_KEYS)
    if readings is None:
        readings = {}
    elif not isinstance(readings, Mapping):
        raise ValueError(f'轨迹 {trajectory_id!r} 段号 {number!r}: readings must be a mapping')
    station = _pick(record, STATION_KEYS)
    if station is None:
        station = default_station
    entry = _pick(record, ENTRY_STATE_KEYS)
    exit_state = _pick(record, EXIT_STATE_KEYS)
    handover = _pick(record, HANDOVER_KEYS)
    if exit_state is None and handover is not None:
        exit_state = handover
    return Segment(
        trajectory_id=trajectory_id,
        segment_number=number,
        declared_count=declared,
        readings=readings,
        station=station,
        entry_state=entry,
        exit_state=exit_state,
    )


def _expand_payload(payload: Any, out: list[Segment]) -> None:
    if isinstance(payload, TrajectorySet):
        out.extend(payload.segments())
        return
    if isinstance(payload, Segment):
        out.append(payload)
        return
    if isinstance(payload, StationShard):
        out.extend(payload.segments)
        return
    if isinstance(payload, Mapping):
        # 形如 {"stations": {站: [记录]}} 或 {"trajectories": [轨迹束]}。
        if 'stations' in payload and isinstance(payload['stations'], Mapping):
            _expand_payload(payload['stations'], out)
            return
        if 'trajectories' in payload and isinstance(payload['trajectories'], (list, tuple)):
            for bundle in payload['trajectories']:
                _expand_payload(bundle, out)
            return
        values = tuple(payload.values())
        if values and all(isinstance(value, (list, tuple)) for value in values):
            # 分站映射：{station: [segment, ...]}。
            for station, records in payload.items():
                for record in records:
                    if isinstance(record, Segment):
                        out.append(record if record.station is not None
                                   else replace(record, station=station))
                    else:
                        out.append(_coerce_segment(record, station))
            return
        if values and all(isinstance(value, Mapping) for value in values):
            # 轨迹映射：{trajectory_id: {"declared_count": n, "segments": [...]}}。
            for trajectory_id, bundle in payload.items():
                bundle = dict(bundle)
                declared = bundle.get('declared_count',
                                      bundle.get('segment_count',
                                                 bundle.get('declared_segments')))
                initial = bundle.get('initial_state',
                                     bundle.get('initial', None))
                for record in bundle.get('segments', ()):  # type: ignore[union-attr]
                    if isinstance(record, Mapping):
                        record = dict(record)
                        record.setdefault('trajectory_id', trajectory_id)
                        if declared is not None:
                            record.setdefault('declared_count', declared)
                        if initial is not None and not _pick(record, ENTRY_STATE_KEYS):
                            # 轨迹级初始工况落在第 1 段的进入工况上。
                            record.setdefault('entry_state', initial)
                    out.append(_coerce_segment(record))
            return
        # 单条分段映射。
        out.append(_coerce_segment(payload))
        return
    if isinstance(payload, (list, tuple)):
        for item in payload:
            # 允许 (station, [records...]) 形式的到达批次（站号可为任意身份）。
            if (isinstance(item, tuple) and len(item) == 2
                    and isinstance(item[1], (list, tuple))
                    and not isinstance(item[0], (list, tuple))):
                for record in item[1]:
                    out.append(_coerce_segment(record, item[0]))
            else:
                _expand_payload(item, out)
        return
    raise TypeError(f'unsupported trajectory payload: {type(payload).__name__}')


def iter_segments(payload: Any) -> tuple[Segment, ...]:
    """把任意受支持的输入形态展开为规范的分段元组（不做顺序校验）。"""
    out: list[Segment] = []
    _expand_payload(payload, out)
    return tuple(out)


def _sort_trajectory_key(trajectory_id: Any) -> Any:
    # 数字身份按数值排，字符串数字也按数值排，其余按类型与字符串排，
    # 保证跨类型身份也有确定且不依赖到达顺序的规范顺序。
    if isinstance(trajectory_id, bool):
        return (2, 'bool', int(trajectory_id))
    if isinstance(trajectory_id, int):
        return (0, trajectory_id)
    if isinstance(trajectory_id, str):
        try:
            return (0, int(trajectory_id))
        except ValueError:
            return (1, trajectory_id)
    return (3, repr(trajectory_id))


def assemble_trajectories(
    payload: Any,
    *,
    numbering: str = 'auto',
    initial_states: Mapping[str, Any] | None = None,
) -> TrajectorySet:
    """合并各站分段并按轨迹身份、连续段号装配成 :class:`TrajectorySet`。

    ``numbering`` 取 ``'auto'``（同时接受 1..N 与 0..N-1）、``'one_based'``
    或 ``'zero_based'``。重复段号、缺段、声明段数不一致都会抛出明确的
    :class:`TrajectoryOrderError`，错误信息携带轨迹身份。
    """
    if numbering not in ('auto', 'one_based', 'zero_based'):
        raise ValueError("numbering must be 'auto', 'one_based' or 'zero_based'")
    raw_segments = iter_segments(payload)
    if not raw_segments:
        raise ValueError('trajectory dataset contains no segments')

    grouped: dict[str, list[Segment]] = {}
    for segment in raw_segments:
        grouped.setdefault(segment.trajectory_id, []).append(segment)
    if initial_states:
        for trajectory_id, state in initial_states.items():
            if trajectory_id not in grouped:
                raise TrajectoryError(
                    f'initial_state refers to unknown trajectory {trajectory_id!r}',
                    trajectory_id)

    trajectories: list[Trajectory] = []
    stations: set[str] = set()
    for trajectory_id in sorted(grouped, key=_sort_trajectory_key):
        segments_here = grouped[trajectory_id]
        counts = {segment.declared_count for segment in segments_here}
        if len(counts) > 1:
            raise DeclaredCountMismatchError(trajectory_id, tuple(counts))
        declared = next(iter(counts))

        numbers = [segment.segment_number for segment in segments_here]
        duplicated = tuple(sorted(
            number for number, amount in Counter(numbers).items() if amount > 1
        ))
        if duplicated:
            raise DuplicateSegmentError(trajectory_id, duplicated)

        unique_numbers = tuple(sorted(set(numbers)))
        one_based = tuple(range(1, declared + 1))
        zero_based = tuple(range(declared))
        if numbering == 'one_based':
            expected, base = one_based, 1
        elif numbering == 'zero_based':
            expected, base = zero_based, 0
        else:
            if unique_numbers == one_based:
                expected, base = one_based, 1
            elif unique_numbers == zero_based:
                expected, base = zero_based, 0
            else:
                expected, base = None, None

        if expected is None or unique_numbers != expected:
            missing = [n for n in (expected or one_based) if n not in set(unique_numbers)]
            allowed = set(expected or one_based)
            unexpected = [n for n in unique_numbers if n not in allowed]
            raise MissingSegmentError(
                trajectory_id, declared, missing, unexpected)

        ordered = tuple(sorted(segments_here, key=lambda item: item.segment_number))

        # 每个交接点收集所有来源的已知工况（段的进入/离开，以及轨迹级初值）。
        boundary: list[list[Any]] = [[] for _ in range(declared + 1)]
        if initial_states and trajectory_id in initial_states:
            boundary[0].append(initial_states[trajectory_id])
        for position, segment in enumerate(ordered):
            if segment.entry_state is not None:
                boundary[position].append(segment.entry_state)
            if segment.exit_state is not None:
                boundary[position + 1].append(segment.exit_state)
            if segment.station is not None:
                stations.add(segment.station)

        trajectories.append(Trajectory(
            trajectory_id=trajectory_id,
            declared_count=declared,
            segments=ordered,
            boundary_evidence=tuple(tuple(values) for values in boundary),
        ))

    return TrajectorySet(
        trajectories=tuple(trajectories),
        stations=tuple(sorted(stations, key=lambda item: str(item))),
    )


# 简短别名。
assemble = assemble_trajectories


def normalize_state(value: Any, state_names: Sequence[str], *,
                    trajectory_id: Any = None, boundary: int | None = None) -> int:
    """把已知工况（状态名或词表坐标）归一化为链坐标。"""
    size = len(state_names)
    if isinstance(value, bool):
        raise ValueError('state coordinate must be an integer, not bool')
    if isinstance(value, int):
        if not 0 <= value < size:
            where = f' trajectory {trajectory_id!r} boundary {boundary}' if trajectory_id is not None else ''
            raise ValueError(f'state coordinate {value} out of range [0, {size}){where}')
        return value
    if isinstance(value, str):
        try:
            return tuple(state_names).index(value)
        except ValueError:
            where = f' trajectory {trajectory_id!r} boundary {boundary}' if trajectory_id is not None else ''
            raise ValueError(
                f'unknown operating state {value!r} for vocabulary {tuple(state_names)}{where}'
            ) from None
    raise TypeError(f'operating state must be a state name or coordinate, got {type(value).__name__}')


def resolve_boundary_evidence(trajectory: Trajectory, state_names: Sequence[str]):
    """归一化并核对一条轨迹全部交接点的已知工况。

    返回长度 N+1 的坐标元组（缺记为 ``None``）；同一交接点的多个证据必须
    指向同一工况，否则抛出 :class:`HandoverConflictError`。
    """
    evidence: list[int | None] = []
    for boundary_index, values in enumerate(trajectory.boundary_evidence):
        if not values:
            evidence.append(None)
            continue
        coordinates = [
            normalize_state(value, state_names, trajectory_id=trajectory.trajectory_id,
                            boundary=boundary_index)
            for value in values
        ]
        if len(set(coordinates)) != 1:
            raise HandoverConflictError(
                trajectory.trajectory_id, boundary_index, tuple(values))
        evidence.append(coordinates[0])
    return tuple(evidence)
