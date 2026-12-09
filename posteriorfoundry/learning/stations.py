"""站点（工作端）统计与多站聚合的共享配方训练。

观测明细始终留在 :class:`Station` 内部；跨端传递的只有每轮的
:class:`StationReport`——每个电路指令的期望计数向量、本地整批对数似然和与
记录数。协调方合并各站报告后，复用
:func:`posteriorfoundry.learning.shared.run_shared_training` 的同一轮内核，
因此：

* 证据拆到不同站：各站只算本地充分统计量；
* 改变站点到达顺序：合并按分量求和（并以 ``fsum`` 收口），与顺序无关；
* 某站置空：其报告为零计数，合并等价于缺席。

三种情形的每轮共享权重、最终发布电路与整批似然都与
:func:`~posteriorfoundry.learning.shared.fit_shared` 的集中参考对齐。
"""
from dataclasses import dataclass
from math import fsum

from ..recipes import bind_recipes, recipes_from_definition
from .shared import collect_counts, run_shared_training, resolve_smoothing

__all__ = [
    'StationReport', 'StationStats', 'WorkerReport', 'Station', 'Worker', 'Site',
    'station_report', 'build_station', 'coerce_stations',
    'merge_reports', 'merge_counts', 'aggregate_reports',
    'station_log_likelihood_sum', 'fit_stations', 'federated_fit',
    'fit_workers', 'distributed_fit', 'train_stations',
]


@dataclass(frozen=True)
class StationReport:
    """工作端一轮 E 步产出的、可跨端传递的充分统计消息。

    ``counts`` 以指令索引为键，值为与该指令参数等长的期望计数元组；
    消息中不含任何观测记录。
    """

    station: str
    record_count: int
    counts: dict[int, tuple[float, ...]]
    log_likelihood_sum: float

    @property
    def is_empty(self):
        return self.record_count == 0


class Station:
    """一个持有本地观测明细的训练站（工作端）。

    构造后记录保存在实例内部；外部只能通过 :meth:`report` 取得统计消息，
    不会直接读到原始证据。
    """

    def __init__(self, name, records=()):
        if not isinstance(name, str) or not name:
            raise ValueError('station name must be a nonempty string')
        self.name = name
        self.records = tuple(dict(record) for record in records)

    def __len__(self):
        return len(self.records)

    def log_likelihood_sum(self, program):
        """仅计算本地记录的对数似然和（不做 E 步计数）。"""
        return station_log_likelihood_sum(program, self.records)

    def report(self, program):
        """对当前发布电路执行本地 E 步，返回 :class:`StationReport`。"""
        if not self.records:
            return StationReport(self.name, 0, {}, 0.0)
        totals = collect_counts(program, self.records)
        counts = {index: tuple(values) for index, values in totals.items()}
        ll_sum = self.log_likelihood_sum(program)
        return StationReport(self.name, len(self.records), counts, ll_sum)

    # 便于把 Station 当作 (name, records) 的来源参与规范化。
    def __iter__(self):
        yield self.name
        yield self.records

    def __repr__(self):
        return f'Station(name={self.name!r}, records={len(self.records)})'


# 命名别名。
Worker = Station
Site = Station
StationStats = StationReport
WorkerReport = StationReport


def station_log_likelihood_sum(program, records):
    """单个工作端本地记录的对数似然和（明细不出站）。"""
    from ..inference.likelihood import log_likelihood
    return fsum(log_likelihood(program, record) for record in records)


def station_report(station, program):
    """计算一个 :class:`Station` 的一轮报告（也接受 ``(name, records)``）。"""
    if isinstance(station, Station):
        return station.report(program)
    if isinstance(station, StationReport):
        return station
    name, records = station
    return Station(name, records).report(program)


def build_station(spec, index=0):
    """把多种站点写法规范化为 :class:`Station`。"""
    if isinstance(spec, Station):
        return spec
    if isinstance(spec, StationReport):
        # 报告是某一轮的消息；无法据此重建记录，包装成只产出该消息的站。
        return _ReportStation(spec)
    if isinstance(spec, Mapping):
        name = spec.get('name', spec.get('station', spec.get('id', f'station_{index}')))
        records = spec.get('records', spec.get('data', ()))
        return Station(name, records)
    if isinstance(spec, (tuple, list)):
        if len(spec) == 2 and isinstance(spec[0], str):
            return Station(spec[0], spec[1])
        # 纯记录序列：按序号命名。
        return Station(f'station_{index}', spec)
    raise ValueError(f'cannot interpret station specification: {spec!r}')


class _ReportStation(Station):
    """仅持有一条预先计算好的报告的站点（用于消息级聚合测试）。"""

    def __init__(self, report):
        super().__init__(report.station, ())
        self._report = report

    def report(self, program):  # noqa: D401 - 协议实现
        return self._report


def coerce_stations(stations):
    """把站点集合规范化为 ``(Station, ...)``，保留给定到达顺序。"""
    if stations is None:
        return ()
    if isinstance(stations, Station):
        return (stations,)
    if isinstance(stations, StationReport):
        return (_ReportStation(stations),)
    try:
        sequence = tuple(stations)
    except TypeError as exc:
        raise ValueError('stations must be a Station, a report, or a sequence of them') from exc
    return tuple(build_station(spec, index) for index, spec in enumerate(sequence))


def merge_reports(reports):
    """合并多站报告的逐指令计数向量。

    每个分量用 :func:`math.fsum` 跨站精确收口，使站点到达顺序只影响各站内部
    顺序累加的末位舍入，不影响 1e-9 量级的对齐。返回与
    :func:`~posteriorfoundry.learning.counts.empty_counts` 同构的可变计数表。
    """
    reports = tuple(reports)
    indices = []
    per_index = {}
    for report in reports:
        for index, vector in report.counts.items():
            if index not in per_index:
                per_index[index] = []
                indices.append(index)
            per_index[index].append(vector)
    merged = {}
    for index in indices:
        vectors = per_index[index]
        size = len(vectors[0])
        if any(len(vector) != size for vector in vectors):
            raise ValueError(
                f'count vector length mismatch at instruction {index}: '
                f'{[len(vector) for vector in vectors]}')
        merged[index] = [fsum(vector[slot] for vector in vectors) for slot in range(size)]
    return merged


def merge_counts(reports):
    """:func:`merge_reports` 的别名。"""
    return merge_reports(reports)


def aggregate_reports(reports):
    """聚合报告并返回 ``(计数表, 整批对数似然和, 总记录数)``。"""
    reports = tuple(reports)
    totals = merge_reports(reports)
    ll_sum = fsum(report.log_likelihood_sum for report in reports)
    record_count = sum(report.record_count for report in reports)
    return totals, ll_sum, record_count


def _order_stations(stations, order):
    if order is None:
        return stations
    ordered = []
    for item in order:
        if isinstance(item, int):
            if item < 0 or item >= len(stations):
                raise ValueError(f'station order index out of range: {item}')
            ordered.append(stations[item])
        else:
            matches = [station for station in stations if station.name == item]
            if not matches:
                raise ValueError(f'unknown station name in arrival order: {item!r}')
            if len(matches) > 1:
                raise ValueError(f'duplicate station name in arrival order: {item!r}')
            ordered.append(matches[0])
    if len(ordered) != len(stations):
        raise ValueError('arrival order must list every station exactly once')
    return tuple(ordered)


def fit_stations(program, stations, recipes=None, iterations=1, pseudocount=0.0,
                 order=None, arrival_order=None):
    """多站同步联邦式共享配方 EM。

    每一轮：按到达顺序让各站对“同一版发布电路”计算本地报告，协调方合并计数
    并执行一次共享 M 步、发布新电路。站点之间不交换观测明细。

    ``recipes`` 为 :class:`~posteriorfoundry.recipes.Recipe` 配置（或序列/紧凑
    映射）；为 ``None`` 时从混合节点的 ``recipe``/``options`` 标注自动派生。
    ``order`` / ``arrival_order`` 可给出站点下标或站名的排列；直接按传入列表
    顺序排列站点同样改变到达顺序。
    """
    ordered_specs = coerce_stations(stations)
    sequence_order = arrival_order if arrival_order is not None else order
    station_tuple = _order_stations(ordered_specs, sequence_order)
    if recipes is None:
        recipes = recipes_from_definition(program)
    recipes_resolved, default_pc = resolve_smoothing(recipes, pseudocount)
    plan = bind_recipes(program, recipes_resolved)
    total_records = sum(len(station) for station in station_tuple)
    if total_records == 0:
        raise ValueError('expected at least one training record across stations')

    def gather_totals(current):
        reports = [station.report(current) for station in station_tuple]
        totals, _, _ = aggregate_reports(reports)
        return totals

    def score_batch(current):
        # 只收集各站本地计算的似然和，协调方不接触记录明细。
        return fsum(station.log_likelihood_sum(current) for station in station_tuple)

    return run_shared_training(program, plan, gather_totals, score_batch,
                               total_records, iterations, default_pc)


# 命名别名。
federated_fit = fit_stations
fit_workers = fit_stations
distributed_fit = fit_stations
train_stations = fit_stations
