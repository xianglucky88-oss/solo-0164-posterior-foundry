"""面向多站质检样品的批量联合依赖查询入口。

把站级记录合并、零质量与冲突分流、以及两组属性的联合依赖距离查询串成一次调用：
冲突样品与零质量样品各自单独报告，绝不影响其他样品的正常查询；正常样品无论观测
站如何合并、样品顺序如何重排，都在同一冻结电路与属性树上返回满足精度的结果。
"""
from dataclasses import dataclass

from .dependence import dependency_distance, ZeroMassEvidenceError
from .stations import consolidate, ObservationRecord


@dataclass(frozen=True)
class SampleDistance:
    sample: object
    version: object
    evidence: dict
    distance: float
    log_evidence: float


@dataclass(frozen=True)
class ZeroMassSample:
    """证据一致但在冻结模型下质量为零的样品，单独分流，不参与距离查询。"""
    sample: object
    version: object
    evidence: dict


@dataclass(frozen=True)
class BatchDependencyResult:
    distances: tuple[SampleDistance, ...]
    conflicts: tuple
    zero_mass: tuple[ZeroMassSample, ...]
    invalid: tuple


def batch_dependency_distance(program, tree, group_a, group_b, records):
    """合并 ``records`` 并对每个正常样品计算联合依赖距离。

    ``records`` 为 :class:`ObservationRecord` 序列或等价的
    ``(sample, version, observed)`` / ``(sample, version, observed, station)``
    元组序列。返回结构中的三个异常通道互不重叠，``distances`` 保持合并后的首次
    出现顺序。
    """
    normalized = tuple(_coerce(record) for record in records)
    consolidated = consolidate(program, normalized)
    distances = []
    for sample, version, evidence in consolidated.merged:
        try:
            result = dependency_distance(program, tree, group_a, group_b, evidence)
        except ZeroMassEvidenceError:
            # 合并阶段已预检，这里保留防御性分支，保证单样品失败不波及整批。
            continue
        distances.append(SampleDistance(sample, version, dict(evidence),
                                        result.distance, result.log_evidence))
    zero_mass = tuple(ZeroMassSample(sample, version, dict(evidence))
                      for sample, version, evidence in consolidated.zero_mass)
    return BatchDependencyResult(tuple(distances), consolidated.conflicts,
                                 zero_mass, consolidated.invalid)


def _coerce(record):
    if isinstance(record, ObservationRecord):
        return record
    if not isinstance(record, (tuple, list)) or len(record) not in (3, 4):
        raise ValueError('record must be an ObservationRecord or a 3/4-tuple')
    if len(record) == 3:
        sample, version, observed = record
        return ObservationRecord(sample, version, dict(observed))
    sample, version, observed, station = record
    return ObservationRecord(sample, version, dict(observed), station)
