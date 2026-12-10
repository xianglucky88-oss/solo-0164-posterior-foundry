"""多质检站观测记录的按样品与观测版本合并。

各质检站只能看到样品的部分属性，同一 ``(sample, version)`` 可能被同值重送，也
可能在不同站之间出现异值冲突。本模块只负责把记录整理成每样品每版本一条的合并
证据，并把三类情况分开报告：

* 正常合并的证据（含同值重送去重）；
* 异值证据冲突，冲突样品不参与后续查询，也不影响其他样品；
* 观测一致但在冻结模型下质量为零的证据，单独标记后再由查询层决定拒绝。
"""
from dataclasses import dataclass, field

from .evidence import encode
from .forward import forward
from ..logmath import ZERO


@dataclass(frozen=True)
class ObservationRecord:
    """单站提交的一条部分观测。

    ``sample`` 与 ``version`` 共同确定归属；``observed`` 为变量状态名映射。
    ``station`` 仅用于在冲突报告中回溯来源，不参与匹配。
    """
    sample: object
    version: object
    observed: dict
    station: object = None


@dataclass(frozen=True)
class ConflictRecord:
    """同一变量在同一样品同一版本上收到不一致的状态值。"""
    sample: object
    version: object
    variable: str
    values: tuple
    stations: tuple


@dataclass(frozen=True)
class ConsolidatedRecords:
    """合并结果，三类记录彼此独立，正常样品保留输入首次出现顺序。"""
    merged: tuple[tuple[object, object, dict], ...]
    conflicts: tuple[ConflictRecord, ...]
    zero_mass: tuple[tuple[object, object, dict], ...]
    invalid: tuple[tuple[object, object, str], ...] = field(default_factory=tuple)


def consolidate(program, records):
    """按样品与观测版本合并站级记录。

    同一样品同一版本上的同值观测自动去重；异值观测生成冲突记录并丢弃该样品该
    版本的全部证据。未知变量或未知状态进入 ``invalid``，同样不阻断其他样品。
    返回结果中每条合并证据都已通过电路的零质量预检并被分类。
    """
    buckets = {}
    order = []
    conflicts = []
    invalid = []
    for record in records:
        key = (record.sample, record.version)
        try:
            encoded = encode(program, record.observed)
        except ValueError as exc:
            # 先校验再建桶：非法记录不得留下空证据桶，避免冒充正常样品。
            invalid.append((record.sample, record.version, str(exc)))
            continue
        if key not in buckets:
            buckets[key] = {'observed': {}, 'sources': {}, 'conflict': False}
            order.append(key)
        bucket = buckets[key]
        for variable, state_index in encoded.items():
            state_name = record.observed[variable]
            if variable in bucket['observed']:
                if bucket['observed'][variable] != state_name:
                    bucket['conflict'] = True
                    bucket['sources'][variable].add((state_name, record.station))
                continue
            bucket['observed'][variable] = state_name
            bucket['sources'][variable] = {(state_name, record.station)}

    merged = []
    zero_mass = []
    for key in order:
        sample, version = key
        bucket = buckets[key]
        if bucket['conflict']:
            for variable, observed in bucket['sources'].items():
                values = tuple(sorted({value for value, _ in observed}))
                if len(values) > 1:
                    stations = tuple(sorted({station for _, station in observed
                                             if station is not None}))
                    conflicts.append(ConflictRecord(sample, version, variable,
                                                    values, stations))
            continue
        observed = dict(bucket['observed'])
        encoded = encode(program, observed)
        if forward(program, encoded)[-1] == ZERO:
            zero_mass.append((sample, version, observed))
        else:
            merged.append((sample, version, observed))
    return ConsolidatedRecords(tuple(merged), tuple(conflicts), tuple(zero_mass),
                               tuple(invalid))
