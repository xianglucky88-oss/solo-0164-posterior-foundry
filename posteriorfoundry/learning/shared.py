"""按配方身份共享混合权重的迭代拟合（集中式参考实现）。

每一轮与既有 :func:`posteriorfoundry.learning.fit.fit` 的 EM 完全同构：

1. 对每条观测做一次条件前向并由反向流得到各混合分支的期望质量
   （:func:`posteriorfoundry.learning.counts.add_counts`）；
2. 配方绑定位置的逐槽计数按选项身份汇总，每组用唯一一份伪计数归一化出
   共享权重；未绑定的叶与混合节点沿用既有计数重估；
3. 发布新电路：绑定位置写入按各自槽位映射后的同一份共享权重，子电路不变。

站点（工作端）路径 :mod:`posteriorfoundry.learning.stations` 复用同一轮内核，
因此证据拆分、到达顺序与空站只改变计数的求和分组，不改变每轮结果。
"""
from dataclasses import dataclass
from math import fsum, isfinite
from typing import Mapping

from ..inference.condition import condition
from ..inference.likelihood import log_likelihood
from .counts import add_counts, empty_counts
from ..recipes import (
    SharingPlan, bind_recipes, recipes_from_definition,
    coerce_recipes,
    pool_recipe_counts, shared_weights_for_counts, apply_shared_weights,
)

__all__ = [
    'SharedRound', 'SharedFitResult', 'collect_counts', 'batch_log_likelihood_sum',
    'shared_round', 'fit_shared', 'shared_fit', 'fit_recipe', 'fit_recipes',
    'run_shared_fit', 'resolve_smoothing',
]


def _validate_smoothing_map(mapping):
    """校验 ``{recipe_name: pseudocount}`` 形式的每组一份平滑设置。"""
    cleaned = {}
    for key, value in mapping.items():
        if not isinstance(key, str) or not key:
            raise ValueError('pseudocount mapping keys must be nonempty recipe names')
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f'pseudocount for recipe {key!r} must be a finite number')
        value = float(value)
        if not isfinite(value) or value < 0:
            raise ValueError(f'pseudocount for recipe {key!r} must be finite and nonnegative')
        cleaned[key] = value
    return cleaned


def resolve_smoothing(recipes, pseudocount):
    """把训练级平滑配置解析为 ``(recipes, default_pseudocount)``。

    * 标量：作为所有未在配方上显式指定的平滑（含未绑定参数）；
    * 映射：每个配方名只接受一份值，并写回该配方；``'*'``/``'default'`` 键
      给出未绑定参数与未列出配方的兜底平滑。
    """
    recipe_tuple = coerce_recipes(recipes)
    if isinstance(pseudocount, Mapping):
        smoothing = _validate_smoothing_map(pseudocount)
        default_pc = float(smoothing.get('*', smoothing.get('default', 0.0)))
        resolved = []
        for recipe in recipe_tuple:
            if recipe.name in smoothing and recipe.pseudocount is None:
                resolved.append(recipe.with_pseudocount(smoothing[recipe.name]))
            else:
                resolved.append(recipe)
        return tuple(resolved), default_pc
    return recipe_tuple, _validate_scalar_pseudocount(pseudocount)


@dataclass(frozen=True)
class SharedRound:
    """一轮共享 M 步发布的快照。"""

    round: int
    weights: dict
    program: object
    log_likelihood_sum: float
    mean_log_likelihood: float


@dataclass(frozen=True)
class SharedFitResult:
    """共享配方拟合的完整结果。

    除属性访问外，还支持既有的二元组解包 ``program, history = result`` 与
    下标访问 ``result[0]`` / ``result[1]``，方便与旧 ``fit`` 调用习惯互换。
    """

    program: object
    history: tuple[float, ...]
    weights_history: tuple[dict, ...]
    round_programs: tuple[object, ...]
    record_count: int
    plan: SharingPlan
    mean_history: tuple[float, ...]
    rounds: tuple[SharedRound, ...] = ()

    @property
    def final_weights(self):
        """最后一轮发布的每组规范共享权重 ``{recipe: (w_option, ...)}``。"""
        return self.weights_history[-1] if self.weights_history else {}

    @property
    def shared_weights(self):
        """``final_weights`` 的别名。"""
        return self.final_weights

    @property
    def mean_log_likelihood(self):
        """最终发布电路在整批证据上的逐样本平均对数似然。"""
        return self.mean_history[-1] if self.mean_history else float('nan')

    def weights_for_round(self, round_number):
        """取第 ``round_number`` 轮（1 基）发布的规范共享权重。"""
        return self.weights_history[round_number - 1]

    def __iter__(self):
        yield self.program
        yield self.history

    def __getitem__(self, index):
        if index == 0:
            return self.program
        if index == 1:
            return self.history
        raise IndexError('SharedFitResult only unpacks as (program, history); '
                         'use .weights_history or .rounds for per-round data')

    def __len__(self):
        return 2


def collect_counts(program, records):
    """在工作端（或集中端）对一批记录执行 E 步，返回逐指令计数表。

    这是不泄露观测明细的充分统计量：返回值只含每个叶/混合指令的期望计数。
    任意一条观测零质量时，:func:`condition` 会抛出 ``ValueError``，拒绝更新。
    """
    totals = empty_counts(program)
    for record in records:
        observed, scores = condition(program, dict(record))
        add_counts(program, observed, scores, totals)
    return totals


def batch_log_likelihood_sum(program, records):
    """整批记录的对数似然之和（与既有 ``fit`` 的历史口径一致，使用 fsum）。"""
    return fsum(log_likelihood(program, record) for record in records)


def run_shared_training(program, plan, gather_totals, score_batch, record_count,
                        iterations=1, pseudocount=0.0):
    """共享 EM 轮内核。

    ``gather_totals(current_program)`` 执行一轮 E 步并返回计数表；
    ``score_batch(current_program)`` 返回当前版本在全部证据上的对数似然和。
    集中端与站点端只提供不同的统计来源，轮次逻辑完全相同。
    ``pseudocount`` 为标量平滑（配方自身的平滑优先）。
    """
    pseudocount = _validate_scalar_pseudocount(pseudocount)
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError('iterations must be a nonnegative integer')
    if record_count is None or record_count < 0:
        raise ValueError('record_count must be a nonnegative integer')
    if record_count == 0:
        raise ValueError('expected at least one training record')

    history = [score_batch(program)]
    weights_history = []
    round_programs = []
    rounds = []
    current = program
    for round_number in range(1, iterations + 1):
        totals = gather_totals(current)
        pooled = pool_recipe_counts(totals, plan)
        shared = shared_weights_for_counts(plan, pooled, pseudocount)
        current = apply_shared_weights(current, plan, totals, shared, pseudocount)
        weights_history.append(dict(shared))
        round_programs.append(current)
        ll_sum = score_batch(current)
        history.append(ll_sum)
        rounds.append(SharedRound(
            round=round_number,
            weights=dict(shared),
            program=current,
            log_likelihood_sum=ll_sum,
            mean_log_likelihood=ll_sum / record_count,
        ))

    mean_history = tuple(value / record_count for value in history)
    return SharedFitResult(
        program=current,
        history=tuple(history),
        weights_history=tuple(weights_history),
        round_programs=tuple(round_programs),
        record_count=record_count,
        plan=plan,
        mean_history=mean_history,
        rounds=tuple(rounds),
    )


def _validate_scalar_pseudocount(pseudocount):
    if isinstance(pseudocount, Mapping):
        raise ValueError('run_shared_training expects a scalar pseudocount; '
                         'resolve_smoothing() first')
    if isinstance(pseudocount, bool) or not isinstance(pseudocount, (int, float)):
        raise ValueError('pseudocount must be a finite nonnegative number')
    pseudocount = float(pseudocount)
    if not isfinite(pseudocount) or pseudocount < 0:
        raise ValueError('pseudocount must be finite and nonnegative')
    return pseudocount


def shared_round(program, recipes, totals, pseudocount=0.0, plan=None):
    """单轮共享 M 步的便捷入口：计数表 -> (新电路, 规范共享权重, 计划)。"""
    pseudocount = _validate_scalar_pseudocount(pseudocount)
    if plan is None:
        plan = bind_recipes(program, recipes)
    pooled = pool_recipe_counts(totals, plan)
    shared = shared_weights_for_counts(plan, pooled, pseudocount)
    published = apply_shared_weights(program, plan, totals, shared, pseudocount)
    return published, shared, plan


def fit_shared(program, records, recipes=None, iterations=1, pseudocount=0.0):
    """集中式共享配方 EM 拟合。

    参数与 :func:`posteriorfoundry.learning.fit.fit` 对齐：``records`` 为观测
    映射序列，``iterations`` 为更新轮数，``pseudocount`` 为所有未在配方上显式
    指定的参数（含配方继承的平滑）使用的伪计数。

    ``recipes`` 可以是 :class:`~posteriorfoundry.recipes.Recipe`（或其序列/紧凑
    映射）；为 ``None`` 时从电路混合节点的 ``recipe``/``options`` 标注自动派生。
    ``pseudocount`` 为标量，或 ``{配方名: 平滑值}`` 映射（每组只接受一份）。

    返回 :class:`SharedFitResult`（可按 ``(program, history)`` 解包）。
    """
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError('iterations must be a nonnegative integer')
    data = tuple(dict(record) for record in records)
    if not data:
        raise ValueError('expected at least one training record')
    if recipes is None:
        recipes = recipes_from_definition(program)
    recipes_resolved, default_pc = resolve_smoothing(recipes, pseudocount)
    default_pc = _validate_scalar_pseudocount(default_pc)
    plan = bind_recipes(program, recipes_resolved)

    def gather_totals(current):
        return collect_counts(current, data)

    def score_batch(current):
        return batch_log_likelihood_sum(current, data)

    return run_shared_training(program, plan, gather_totals, score_batch,
                               len(data), iterations, default_pc)


# 命名别名，覆盖不同调用习惯。
shared_fit = fit_shared
fit_recipe = fit_shared
fit_recipes = fit_shared
run_shared_fit = fit_shared
share_fit = fit_shared
fit_with_shared_weights = fit_shared
fit_shared_recipe = fit_shared
train_shared = fit_shared
shared_training = fit_shared
