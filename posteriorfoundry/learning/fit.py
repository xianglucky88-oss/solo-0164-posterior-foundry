"""迭代更新模型并记录每个版本的批量似然。"""
from math import fsum, isfinite
from ..inference.condition import condition
from .counts import add_counts, empty_counts
from ..inference.likelihood import log_likelihood
from .reestimate import reestimate


def _extract_recipe_options(options):
    recipes = options.pop('recipes', None)
    if recipes is None:
        recipes = options.pop('recipe', None)
    if recipes is None:
        recipes = options.pop('groups', None)
    if recipes is None:
        recipes = options.pop('sharing', None)
    if recipes is None:
        recipes = options.pop('shared_recipes', None)
    return recipes


def fit(program, records, iterations=1, pseudocount=0.0, recipes=None, **options):
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError('iterations must be a nonnegative integer')
    data = tuple(dict(record) for record in records)
    if not data:
        raise ValueError('expected at least one training record')

    # 配方身份共享路径：按选项身份汇总多个位置的分支计数，每组一份平滑设置。
    # 显式新入口为 posteriorfoundry.fit_shared；这里让既有 fit 也能接收共享配置。
    if recipes is None:
        recipes = _extract_recipe_options(options)
    if options:
        raise TypeError('unexpected keyword argument(s): ' + ', '.join(sorted(options)))

    if recipes is None:
        # 电路可能直接在 Mixture 节点上携带 recipe/options 标注。
        from ..recipes import recipes_from_definition
        recipes = recipes_from_definition(program) or None

    if recipes is not None:
        from .shared import fit_shared
        result = fit_shared(program, data, recipes, iterations=iterations,
                           pseudocount=pseudocount)
        return result.program, result.history

    if not isfinite(pseudocount) or pseudocount < 0:
        raise ValueError('pseudocount must be finite and nonnegative')

    history = [fsum(log_likelihood(program, record) for record in data)]
    for _ in range(iterations):
        totals = empty_counts(program)
        for record in data:
            observed, scores = condition(program, record)
            add_counts(program, observed, scores, totals)
        program = reestimate(program, totals, pseudocount)
        history.append(fsum(log_likelihood(program, record) for record in data))
    return program, tuple(history)
