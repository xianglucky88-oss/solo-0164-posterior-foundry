"""共享配方权重与多站对齐的离线测试（仅依赖标准库）。

运行：``python3 -B -m unittest discover -s tests -v``
"""
import math
import random
import unittest
from math import fsum

from posteriorfoundry import (
    Variable, Leaf, Product, Mixture, Definition, compile_circuit,
    log_likelihood, mean_log_likelihood, Recipe, OptionBinding,
    fit_shared, fit_stations, fit, Station, bind_recipes,
    recipes_from_definition, read_shared_weights,
)
from posteriorfoundry.inference.sampling import samples
from posteriorfoundry.learning.counts import empty_counts, add_counts
from posteriorfoundry.inference.condition import condition
from posteriorfoundry.recipes import pool_recipe_counts, shared_weights_for_counts, apply_shared_weights


def build_circuit():
    variables = (
        Variable('a1', ('x', 'y')), Variable('a2', ('p', 'q')),
        Variable('b1', ('m', 'n')), Variable('b2', ('r', 's')),
    )
    nodes = {
        'a_v_1': Leaf('a1', (0.80, 0.20)), 'a_v_2': Leaf('a2', (0.70, 0.30)),
        'a_c_1': Leaf('a1', (0.45, 0.55)), 'a_c_2': Leaf('a2', (0.60, 0.40)),
        'a_h_1': Leaf('a1', (0.25, 0.75)), 'a_h_2': Leaf('a2', (0.35, 0.65)),
        'mix_a_vanilla': Product(('a_v_1', 'a_v_2')),
        'mix_a_caramel': Product(('a_c_1', 'a_c_2')),
        'mix_a_hazel': Product(('a_h_1', 'a_h_2')),
        'recipe_a': Mixture(('mix_a_vanilla', 'mix_a_caramel', 'mix_a_hazel'),
                            (0.60, 0.30, 0.10)),
        'b_h_1': Leaf('b1', (0.20, 0.80)), 'b_h_2': Leaf('b2', (0.55, 0.45)),
        'b_v_1': Leaf('b1', (0.75, 0.25)), 'b_v_2': Leaf('b2', (0.85, 0.15)),
        'b_c_1': Leaf('b1', (0.40, 0.60)), 'b_c_2': Leaf('b2', (0.50, 0.50)),
        'mix_b_hazel': Product(('b_h_1', 'b_h_2')),
        'mix_b_vanilla': Product(('b_v_1', 'b_v_2')),
        'mix_b_caramel': Product(('b_c_1', 'b_c_2')),
        'recipe_b': Mixture(('mix_b_hazel', 'mix_b_vanilla', 'mix_b_caramel'),
                            (0.15, 0.55, 0.30)),
        'root': Product(('recipe_a', 'recipe_b')),
    }
    return compile_circuit(Definition(variables, nodes, 'root'))


RECIPE = Recipe(
    name='drink',
    options=('vanilla', 'caramel', 'hazelnut'),
    bindings=(
        OptionBinding('recipe_a', ('vanilla', 'caramel', 'hazelnut')),
        OptionBinding('recipe_b', ('hazelnut', 'vanilla', 'caramel')),
    ),
    pseudocount=0.05,
)


def build_records(count=120):
    program = build_circuit()
    nodes = dict(program.definition.nodes)
    target = {'vanilla': 0.45, 'caramel': 0.35, 'hazelnut': 0.20}
    nodes['recipe_a'] = Mixture(nodes['recipe_a'].children,
                               tuple(target[o] for o in ('vanilla', 'caramel', 'hazelnut')))
    nodes['recipe_b'] = Mixture(nodes['recipe_b'].children,
                               tuple(target[o] for o in ('hazelnut', 'vanilla', 'caramel')))
    truth = compile_circuit(Definition(program.definition.variables, nodes, 'root'))
    return list(samples(truth, {}, count, random.Random(4242)))


class SharedRecipeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.program = build_circuit()
        cls.records = build_records()
        cls.iters = 5
        cls.central = fit_shared(cls.program, cls.records, [RECIPE], iterations=cls.iters)
        cls.central_mean = mean_log_likelihood(cls.central.program, cls.records)

    def test_plan_parses_reordered_slots(self):
        plan = bind_recipes(self.program, [RECIPE])
        self.assertEqual(
            plan.by_index[self.program.order.index('recipe_b')].slot_options,
            ('hazelnut', 'vanilla', 'caramel'))
        self.assertEqual(len(plan.positions), 2)

    def test_each_round_publishes_one_shared_vector_per_position(self):
        plan = self.central.plan
        for rnd, weights in enumerate(self.central.weights_history, start=1):
            canon = dict(zip(RECIPE.options, weights['drink']))
            published = self.central.round_programs[rnd - 1]
            readback = read_shared_weights(published, plan)['drink']
            for option, value in canon.items():
                self.assertAlmostEqual(readback[option], value, delta=1e-15)
            # 原有子电路（子节点引用）保持不变。
            self.assertEqual(published.definition.nodes['recipe_a'].children,
                             self.program.definition.nodes['recipe_a'].children)
            self.assertEqual(published.definition.nodes['recipe_b'].children,
                             self.program.definition.nodes['recipe_b'].children)

    def test_matches_independent_raw_reference(self):
        plan = bind_recipes(self.program, [RECIPE])
        current = self.program
        for rnd in range(self.iters):
            totals = empty_counts(current)
            for record in self.records:
                observed, scores = condition(current, record)
                add_counts(current, observed, scores, totals)
            pooled = pool_recipe_counts(totals, plan)
            shared = shared_weights_for_counts(plan, pooled, 0.0)
            current = apply_shared_weights(current, plan, totals, shared, 0.0)
            for option_index in range(len(RECIPE.options)):
                self.assertAlmostEqual(
                    self.central.weights_history[rnd]['drink'][option_index],
                    shared['drink'][option_index], delta=1e-15)

    def _assert_aligns(self, result, label):
        worst_weight = 0.0
        for central_w, dist_w in zip(self.central.weights_history, result.weights_history):
            for i in range(len(RECIPE.options)):
                worst_weight = max(worst_weight, abs(central_w['drink'][i] - dist_w['drink'][i]))
        dist_mean = mean_log_likelihood(result.program, self.records)
        self.assertLessEqual(worst_weight, 1e-9, f'{label} weight mismatch {worst_weight}')
        self.assertLessEqual(abs(dist_mean - self.central_mean), 1e-9,
                             f'{label} mean LL mismatch')
        for position in ('recipe_a', 'recipe_b'):
            expected = self.central.program.definition.nodes[position].weights
            actual = result.program.definition.nodes[position].weights
            self.assertLessEqual(max(abs(a - b) for a, b in zip(expected, actual)),
                                  1e-9, f'{label} circuit {position}')

    def test_split_stations_align(self):
        third = len(self.records) // 3
        stations = [
            Station('north', self.records[:third]),
            Station('east', self.records[third:2 * third]),
            Station('south', self.records[2 * third:]),
        ]
        result = fit_stations(self.program, stations, [RECIPE], iterations=self.iters)
        self._assert_aligns(result, 'split')

    def test_arrival_order_and_empty_station_align(self):
        third = len(self.records) // 3
        s1 = Station('north', self.records[:third])
        s2 = Station('east', self.records[third:2 * third])
        s3 = Station('south', self.records[2 * third:])
        empty = Station('empty', ())
        reordered = fit_stations(self.program, [s1, s2, s3], [RECIPE],
                                 iterations=self.iters, order=['south', 'north', 'east'])
        self._assert_aligns(reordered, 'reordered')
        with_empty = fit_stations(self.program, [s1, empty, s2, s3], [RECIPE],
                                  iterations=self.iters)
        self._assert_aligns(with_empty, 'empty')
        empty_first = fit_stations(
            self.program, [empty, s3, s1, s2], [RECIPE], iterations=self.iters,
            order=['east', 'south', 'empty', 'north'])
        self._assert_aligns(empty_first, 'empty-first-reordered')

    def test_many_tiny_stations_align(self):
        stations = [Station(f's{i}', [record]) for i, record in enumerate(self.records)]
        result = fit_stations(self.program, stations, [RECIPE], iterations=self.iters)
        self._assert_aligns(result, 'tiny-stations')

    def test_option_reorder_identity_invariant(self):
        reordered_recipe = Recipe(
            name='drink',
            options=('hazelnut', 'vanilla', 'caramel'),
            bindings=(
                OptionBinding('recipe_b', ('hazelnut', 'vanilla', 'caramel')),
                OptionBinding('recipe_a', ('vanilla', 'caramel', 'hazelnut')),
            ),
            pseudocount=0.05,
        )
        result = fit_shared(self.program, self.records, [reordered_recipe],
                            iterations=self.iters)
        original = dict(zip(RECIPE.options, self.central.final_weights['drink']))
        swapped = dict(zip(reordered_recipe.options, result.final_weights['drink']))
        for option in RECIPE.options:
            self.assertAlmostEqual(original[option], swapped[option], delta=1e-12)
        for position in ('recipe_a', 'recipe_b'):
            self.assertEqual(
                [round(w, 12) for w in self.central.program.definition.nodes[position].weights],
                [round(w, 12) for w in result.program.definition.nodes[position].weights])

    def test_validation_errors_are_clear(self):
        def expect_value_error(fn):
            with self.assertRaises(ValueError):
                fn()

        def missing_recipe():
            return Recipe(
                'drink', ('vanilla', 'caramel', 'hazelnut'),
                [OptionBinding('recipe_a', ('vanilla', 'caramel')),
                 OptionBinding('recipe_b', ('hazelnut', 'vanilla', 'caramel'))])

        def duplicate_recipe():
            return Recipe(
                'drink', ('vanilla', 'caramel', 'hazelnut'),
                [OptionBinding('recipe_a', ('vanilla', 'vanilla', 'caramel')),
                 OptionBinding('recipe_b', ('hazelnut', 'vanilla', 'caramel'))])

        # 缺项/重复在配方构造或绑定校验阶段都必须是明确的 ValueError。
        with self.assertRaises(ValueError):
            missing_recipe()
        with self.assertRaises(ValueError):
            duplicate_recipe()
        expect_value_error(lambda: bind_recipes(self.program, [missing_recipe()]))
        expect_value_error(lambda: bind_recipes(self.program, [duplicate_recipe()]))
        expect_value_error(lambda: Recipe('r', ('a', 'a'), {'recipe_a': ('a', 'a')}))
        ghost_recipe = Recipe('drink', ('v', 'c', 'h'),
                              [OptionBinding('ghost', ('v', 'c', 'h'))])
        expect_value_error(lambda: bind_recipes(self.program, [ghost_recipe]))
        leaf_recipe = Recipe('drink', ('x', 'y'),
                              [OptionBinding('a_v_1', ('x', 'y'))])
        expect_value_error(lambda: bind_recipes(self.program, [leaf_recipe]))
        two_recipes = [
            Recipe('r1', ('v', 'c', 'h'), [OptionBinding('recipe_a', ('v', 'c', 'h'))]),
            Recipe('r2', ('v', 'c', 'h'),
                   [OptionBinding('recipe_a', ('v', 'c', 'h')),
                    OptionBinding('recipe_b', ('h', 'v', 'c'))])]
        expect_value_error(lambda: bind_recipes(self.program, two_recipes))
        expect_value_error(lambda: Recipe('r', ('a', 'b'),
                                         {'recipe_a': ('a', 'b')}, pseudocount=-1))
        expect_value_error(lambda: fit_shared(self.program, [], [RECIPE]))
        expect_value_error(lambda: fit_stations(self.program, [Station('e', ())], [RECIPE]))
        expect_value_error(lambda: fit_stations(
            self.program, [Station('a', self.records[:10]), Station('b', self.records[10:20])],
            [RECIPE], order=['missing']))

    def test_impossible_evidence_rejects_update(self):
        variable = Variable('v', ('x', 'y'))
        impossible = compile_circuit(Definition(
            (variable,),
            {'l1': Leaf('v', (0.0, 1.0)), 'l2': Leaf('v', (0.0, 1.0)),
             'root': Mixture(('l1', 'l2'), (0.5, 0.5))}, 'root'))
        recipe = Recipe('r', ('a', 'b'), {'root': ('a', 'b')})
        with self.assertRaises(ValueError):
            fit_shared(impossible, [{'v': 'x'}], [recipe], iterations=1)
        with self.assertRaises(ValueError):
            fit_stations(impossible, [Station('bad', [{'v': 'x'}])], [recipe], iterations=1)

    def test_annotation_style_and_fit_hook(self):
        variables = (Variable('x', ('0', '1')), Variable('y', ('0', '1')))
        nodes = {
            'xa': Leaf('x', (0.9, 0.1)), 'xb': Leaf('x', (0.2, 0.8)),
            'ya': Leaf('y', (0.8, 0.2)), 'yb': Leaf('y', (0.3, 0.7)),
            'm1': Mixture(('xa', 'xb'), (0.7, 0.3), recipe='r', options=('a', 'b')),
            'm2': Mixture(('yb', 'ya'), (0.4, 0.6), recipe='r', options=('b', 'a')),
            'root': Product(('m1', 'm2')),
        }
        annotated = compile_circuit(Definition(variables, nodes, 'root'))
        derived = recipes_from_definition(annotated)
        self.assertEqual([r.name for r in derived], ['r'])
        xy_records = [{'x': '0', 'y': '0'}, {'x': '0', 'y': '1'},
                      {'x': '1', 'y': '0'}, {'x': '1', 'y': '1'}] * 15
        program, history = fit(annotated, xy_records, iterations=3, pseudocount=0.1)
        plan = bind_recipes(program, derived)
        weights = read_shared_weights(program, plan)['r']
        self.assertAlmostEqual(program.definition.nodes['m1'].weights[0], weights['a'],
                               delta=1e-15)
        self.assertAlmostEqual(program.definition.nodes['m2'].weights[1], weights['a'],
                               delta=1e-15)
        self.assertEqual(len(history), 4)

    def test_result_tuple_protocol(self):
        result = fit_shared(self.program, self.records[:30], [RECIPE], iterations=2)
        program, history = result
        self.assertIs(program, result.program)
        self.assertIs(history, result.history)
        self.assertIs(result[0], result.program)
        self.assertEqual(len(result.rounds), 2)
        self.assertAlmostEqual(result.rounds[0].mean_log_likelihood,
                               result.mean_history[1], delta=1e-15)

    def test_demo_workflow_report_aligned(self):
        from posteriorfoundry.example import shared_recipe_report
        report = shared_recipe_report(iterations=4)
        self.assertTrue(report['all_aligned'])
        for scenario in report['station_scenarios']:
            self.assertLessEqual(scenario['max_round_weight_abs_diff'], 1e-9)
            self.assertLessEqual(scenario['mean_log_likelihood_abs_diff'], 1e-9)


if __name__ == '__main__':
    unittest.main()
