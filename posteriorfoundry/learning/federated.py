"""多站（联邦式）共享配方训练的模块路径别名。

规范实现位于 :mod:`posteriorfoundry.learning.stations`。
"""
from .stations import (
    StationReport, StationStats, WorkerReport, Station, Worker, Site,
    station_report, build_station, coerce_stations,
    merge_reports, merge_counts, aggregate_reports,
    station_log_likelihood_sum, fit_stations, federated_fit,
    fit_workers, distributed_fit, train_stations,
)
from .shared import fit_shared, SharedFitResult, SharedRound

__all__ = [
    'StationReport', 'StationStats', 'WorkerReport', 'Station', 'Worker', 'Site',
    'station_report', 'build_station', 'coerce_stations',
    'merge_reports', 'merge_counts', 'aggregate_reports',
    'station_log_likelihood_sum', 'fit_stations', 'federated_fit',
    'fit_workers', 'distributed_fit', 'train_stations',
    'fit_shared', 'SharedFitResult', 'SharedRound',
]
