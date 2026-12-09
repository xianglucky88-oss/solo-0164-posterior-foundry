"""生成具有共享叶及部分观测的离线示例。"""
from .compile import compile_circuit
from .definition import Definition
from .domain import Variable
from .node import Leaf, Product, Mixture
from .recipes import Recipe, OptionBinding


def example():
    variables = (Variable('tone', ('bright', 'dull')), Variable('surface', ('smooth', 'rough')),
                 Variable('shape', ('round', 'long')))
    nodes = {'bright': Leaf('tone', (.85, .15)), 'dull': Leaf('tone', (.25, .75)),
             'smooth': Leaf('surface', (.9, .1)), 'rough': Leaf('surface', (.2, .8)),
             'shape': Leaf('shape', (.3, .7)), 'high': Product(('bright','smooth','shape')),
             'low': Product(('dull','rough','shape')), 'root': Mixture(('high','low'), (.6, .4))}
    return compile_circuit(Definition(variables, nodes, 'root'))


def recipe_circuit():
    """同一配方在两个位置出现、选项换序且同名选项接不同子电路的初始电路。

    配方 ``taste`` 的三个选项 ``mild/rich/smoky`` 分别绑定到：

    * ``recipe_a``（槽位顺序 mild/rich/smoky）下覆盖变量块 ``a1/a2`` 的子电路；
    * ``recipe_b``（槽位顺序 smoky/mild/rich，即换序）下覆盖变量块 ``b1/b2``
      的另一套子电路。

    两个位置的初始权重故意不同，演示不共享时权重会各自分开。
    """
    variables = (Variable('a1', ('x', 'y')), Variable('a2', ('p', 'q')),
                 Variable('b1', ('m', 'n')), Variable('b2', ('r', 's')))
    nodes = {
        'a_m1': Leaf('a1', (0.80, 0.20)), 'a_m2': Leaf('a2', (0.70, 0.30)),
        'a_r1': Leaf('a1', (0.45, 0.55)), 'a_r2': Leaf('a2', (0.60, 0.40)),
        'a_s1': Leaf('a1', (0.25, 0.75)), 'a_s2': Leaf('a2', (0.35, 0.65)),
        'a_mild': Product(('a_m1', 'a_m2')),
        'a_rich': Product(('a_r1', 'a_r2')),
        'a_smoky': Product(('a_s1', 'a_s2')),
        'recipe_a': Mixture(('a_mild', 'a_rich', 'a_smoky'), (0.60, 0.30, 0.10)),
        'b_s1': Leaf('b1', (0.20, 0.80)), 'b_s2': Leaf('b2', (0.55, 0.45)),
        'b_m1': Leaf('b1', (0.75, 0.25)), 'b_m2': Leaf('b2', (0.85, 0.15)),
        'b_r1': Leaf('b1', (0.40, 0.60)), 'b_r2': Leaf('b2', (0.50, 0.50)),
        'b_smoky': Product(('b_s1', 'b_s2')),
        'b_mild': Product(('b_m1', 'b_m2')),
        'b_rich': Product(('b_r1', 'b_r2')),
        # 槽位顺序为 smoky/mild/rich，与 recipe_a 的身份顺序不同。
        'recipe_b': Mixture(('b_smoky', 'b_mild', 'b_rich'), (0.15, 0.55, 0.30)),
        'root': Product(('recipe_a', 'recipe_b')),
    }
    return compile_circuit(Definition(variables, nodes, 'root'))


def recipe_spec(pseudocount=0.05):
    """与 :func:`recipe_circuit` 配套的配方身份绑定（每组一份平滑设置）。"""
    return Recipe(
        name='taste',
        options=('mild', 'rich', 'smoky'),
        bindings=(
            OptionBinding('recipe_a', ('mild', 'rich', 'smoky')),
            OptionBinding('recipe_b', ('smoky', 'mild', 'rich')),
        ),
        pseudocount=pseudocount,
    )


def recipe_records(count=120, seed=20261209):
    """用共享目标权重的真值电路离线生成完整观测（确定性种子）。"""
    import random
    from .inference.sampling import samples
    program = recipe_circuit()
    nodes = dict(program.definition.nodes)
    target = {'mild': 0.45, 'rich': 0.35, 'smoky': 0.20}
    nodes['recipe_a'] = Mixture(nodes['recipe_a'].children,
                                tuple(target[o] for o in ('mild', 'rich', 'smoky')))
    nodes['recipe_b'] = Mixture(nodes['recipe_b'].children,
                                tuple(target[o] for o in ('smoky', 'mild', 'rich')))
    truth = compile_circuit(Definition(program.definition.variables, nodes, 'root'))
    return list(samples(truth, {}, count, random.Random(seed)))


def shared_recipe_report(iterations=6):
    """运行集中参考与多种站点拆分，返回可 JSON 序列化的对齐报告。"""
    from math import fsum
    from .inference.likelihood import log_likelihood
    from .learning.shared import fit_shared
    from .learning.stations import Station, fit_stations

    program = recipe_circuit()
    recipe = recipe_spec()
    records = recipe_records()
    central = fit_shared(program, records, [recipe], iterations=iterations)
    central_mean = fsum(log_likelihood(central.program, r) for r in records) / len(records)
    central_weights = [dict(zip(recipe.options, w['taste']))
                       for w in central.weights_history]

    def station_run(label, stations, order=None):
        result = fit_stations(program, stations, [recipe], iterations=iterations, order=order)
        worst_w = max(
            max(abs(cw['taste'][i] - dw['taste'][i])
                for i in range(len(recipe.options)))
            for cw, dw in zip(central.weights_history, result.weights_history))
        mean = fsum(log_likelihood(result.program, r) for r in records) / len(records)
        final_nodes = {}
        for position in ('recipe_a', 'recipe_b'):
            final_nodes[position] = list(result.program.definition.nodes[position].weights)
        return {
            'scenario': label,
            'max_round_weight_abs_diff': worst_w,
            'mean_log_likelihood': mean,
            'mean_log_likelihood_abs_diff': abs(mean - central_mean),
            'final_recipe_a_weights': final_nodes['recipe_a'],
            'final_recipe_b_weights': final_nodes['recipe_b'],
            'aligned_1e-9': bool(worst_w <= 1e-9 and abs(mean - central_mean) <= 1e-9),
        }

    third = len(records) // 3
    stations = [
        Station('north', records[:third]),
        Station('east', records[third:2 * third]),
        Station('south', records[2 * third:]),
    ]
    empty = Station('empty', ())
    scenarios = [
        station_run('split_three_stations', stations),
        station_run('arrival_reordered', stations, order=['south', 'north', 'east']),
        station_run('one_empty_station', [stations[0], empty, stations[1], stations[2]]),
        station_run('empty_first_reordered', [empty, stations[2], stations[0], stations[1]],
                    order=['east', 'south', 'empty', 'north']),
    ]
    return {
        'recipe': recipe.name,
        'options': list(recipe.options),
        'records': len(records),
        'iterations': iterations,
        'central_final_shared_weights': central_weights[-1],
        'central_final_mean_log_likelihood': central_mean,
        'central_history_sum_log_likelihood': list(central.history),
        'station_scenarios': scenarios,
        'all_aligned': all(item['aligned_1e-9'] for item in scenarios),
    }


