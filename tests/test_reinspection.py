"""自适应复检核算的测试套件。

覆盖：与独立暴力参考实现的精确一致性、局部条件、预算截停、零概率
分支豁免、缺分支/重复测试/环/读数冲突/证据无解的定位、派生分类
目标、重切样品与节点迁移不变性，以及大属性空间下不展开全赋值。
"""
import sys
import unittest
from fractions import Fraction
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TEST_DIR))
sys.path.insert(0, str(TEST_DIR.parent))

from reinspection import (Attribute, Condition, EvidenceError, Factor, Reading,
                          ReadingError, Sample, SchemeError, Test,
                          LeafNode, Scheme, TestNode)
from reinspection.inference import InspectionEngine
from reinspection.io_json import load_problem, run_payload, serialize
from reinspection.model import Classifier

from brute_force import brute_force


def binary_sample(sample_id='s', prior_p=0.5, evidence=(), extra_attributes=()):
    attributes = (Attribute('x', ('0', '1')), Attribute('y', ('a', 'b'))) + tuple(
        extra_attributes)
    priors = (
        Factor(('x',), [(('0',), Fraction(1 - prior_p)), (('1',), Fraction(prior_p))]),
        Factor(('y',), [(('a',), Fraction(3, 5)), (('b',), Fraction(2, 5))]),
    )
    return Sample(sample_id, attributes, priors, tuple(evidence))


def binary_tests():
    x_test = Test('x_test', 2, (
        Reading('x0', (Condition({'x': '0'}),)),
        Reading('x1', (Condition({'x': '1'}),)),
    ))
    partial = Test('partial', 4, (
        Reading('low', (Condition({'x': '0', 'y': 'a'}),)),
        Reading('high', (Condition({'x': '1'}), Condition({'y': 'b'}))),
    ))
    return x_test, partial


def identity_costs(labels):
    return {true: {pred: (0 if pred == true else 1) for pred in labels}
            for true in labels}


def make_engine(samples, tests, scheme, budget=100, classifiers=None):
    if classifiers is None:
        classifiers = tuple(
            (sample.sample_id,
             Classifier('x' if 'x' in {a.name for a in sample.attributes}
                        else sample.attributes[0].name,
                        tuple(sample.attributes[0].values), None,
                        identity_costs(tuple(sample.attributes[0].values))))
            for sample in samples)
    return InspectionEngine(
        tuple((sample.sample_id, sample) for sample in samples),
        tuple((test.name, test) for test in tests),
        classifiers, scheme, budget)


def assert_matches_reference(test_case, engine):
    outcome = engine.run()
    pmf, loss, p_leaf, p_cutoff = brute_force(engine)
    test_case.assertEqual(dict(outcome.spend_pmf), pmf)
    test_case.assertEqual(outcome.expected_loss, loss)
    test_case.assertEqual(outcome.p_leaf, p_leaf)
    test_case.assertEqual(outcome.p_cutoff, p_cutoff)
    test_case.assertEqual(outcome.p_leaf + outcome.p_cutoff, Fraction(1))
    test_case.assertEqual(sum(outcome.spend_pmf.values(), Fraction(0)), Fraction(1))


class ReferenceComparisonTests(unittest.TestCase):
    def assert_matches_reference(self, engine):
        assert_matches_reference(self, engine)

    def test_single_sample_full_path(self):
        x_test, partial = binary_tests()
        sample = binary_sample(prior_p=0.3)
        scheme = Scheme({
            'n0': TestNode('n0', 's', 'x_test', {'x0': 'leaf', 'x1': 'n1'}),
            'n1': TestNode('n1', 's', 'partial',
                           {'low': 'leaf', 'high': 'leaf'}),
            'leaf': LeafNode('leaf'),
        }, 'n0')
        self.assert_matches_reference(make_engine((sample,), (x_test, partial), scheme))

    def test_two_independent_samples(self):
        x_test, partial = binary_tests()
        s1 = binary_sample('s1', prior_p=0.3, evidence=(Condition({'y': 'a'}),))
        s2 = binary_sample('s2', prior_p=0.65)
        scheme = Scheme({
            'n0': TestNode('n0', 's1', 'x_test', {'x0': 'n1', 'x1': 'n1'}),
            'n1': TestNode('n1', 's2', 'partial',
                           {'low': 'leaf', 'high': 'leaf'}),
            'leaf': LeafNode('leaf'),
        }, 'n0')
        engine = make_engine((s1, s2), (x_test, partial), scheme, budget=100)
        self.assert_matches_reference(engine)

    def test_budget_cutoff_matches_reference(self):
        x_test, partial = binary_tests()
        sample = binary_sample(prior_p=0.3)
        scheme = Scheme({
            'n0': TestNode('n0', 's', 'x_test', {'x0': 'n1', 'x1': 'n1'}),
            'n1': TestNode('n1', 's', 'partial',
                           {'low': 'leaf', 'high': 'leaf'}),
            'leaf': LeafNode('leaf'),
        }, 'n0')
        for budget in (0, 1, 2, 5, 6, 100):
            self.assert_matches_reference(
                make_engine((sample,), (x_test, partial), scheme, budget=budget))

    def test_partial_conditions_and_derived_labels(self):
        x_test, partial = binary_tests()
        sample = binary_sample(prior_p=0.42, evidence=(Condition({'y': ('a', 'b')}),))
        classifier = Classifier(
            ('L0', 'L1'), ('L0', 'L1'),
            {'L0': (Condition({'x': '0'}),),
             'L1': (Condition({'x': '1'}),)},
            {'L0': {'L0': 0, 'L1': 7}, 'L1': {'L0': 3, 'L1': 0}})
        scheme = Scheme({
            'n0': TestNode('n0', 's', 'partial',
                           {'low': 'leaf', 'high': 'leaf'}),
            'leaf': LeafNode('leaf'),
        }, 'n0')
        engine = make_engine((sample,), (x_test, partial), scheme,
                             classifiers=(('s', classifier),))
        self.assert_matches_reference(engine)


class ValidationTests(unittest.TestCase):
    def _engine_kwargs(self, sample=None, tests=None, scheme=None):
        sample = sample or binary_sample()
        tests = tests or binary_tests()
        return make_engine((sample,), tests, scheme)

    def test_impossible_initial_evidence_is_localized(self):
        sample = binary_sample(evidence=(Condition({'x': '0'}), Condition({'x': '1'})))
        x_test, _ = binary_tests()
        scheme = Scheme({'n0': TestNode('n0', 's', 'x_test',
                                        {'x0': 'leaf', 'x1': 'leaf'}),
                         'leaf': LeafNode('leaf')}, 'n0')
        with self.assertRaises(EvidenceError) as caught:
            make_engine((sample,), (x_test,), scheme)
        self.assertEqual(caught.exception.location, {'sample': 's'})
        self.assertEqual(caught.exception.detail()['kind'], 'evidence_impossible')

    def test_reading_gap_is_localized_to_test(self):
        bad = Test('bad', 1, (Reading('only', (Condition({'x': '0'}),)),))
        sample = binary_sample()
        scheme = Scheme({'n0': TestNode('n0', 's', 'bad', {'only': 'leaf'}),
                         'leaf': LeafNode('leaf')}, 'n0')
        with self.assertRaises(ReadingError) as caught:
            make_engine((sample,), (bad,), scheme)
        self.assertIn('bad', caught.exception.message)

    def test_reading_overlap_is_localized(self):
        bad = Test('bad', 1, (
            Reading('r1', (Condition({'x': ('0', '1')}),)),
            Reading('r2', (Condition({'x': '1'}),)),
        ))
        sample = binary_sample()
        scheme = Scheme({'n0': TestNode('n0', 's', 'bad',
                                        {'r1': 'leaf', 'r2': 'leaf'}),
                         'leaf': LeafNode('leaf')}, 'n0')
        with self.assertRaises(ReadingError):
            make_engine((sample,), (bad,), scheme)

    def test_missing_positive_probability_branch(self):
        x_test, _ = binary_tests()
        sample = binary_sample(prior_p=0.5)
        scheme = Scheme({'n0': TestNode('n0', 's', 'x_test', {'x0': 'leaf'}),
                         'leaf': LeafNode('leaf')}, 'n0')
        with self.assertRaises(SchemeError) as caught:
            make_engine((sample,), (x_test,), scheme).run()
        self.assertEqual(caught.exception.location['node'], 'n0')
        self.assertEqual(caught.exception.location['reading'], 'x1')

    def test_missing_zero_probability_branch_is_allowed(self):
        x_test, _ = binary_tests()
        sample = binary_sample(evidence=(Condition({'x': '0'}),))
        scheme = Scheme({'n0': TestNode('n0', 's', 'x_test', {'x0': 'leaf'}),
                         'leaf': LeafNode('leaf')}, 'n0')
        outcome = make_engine((sample,), (x_test,), scheme).run()
        self.assertEqual(outcome.p_leaf, Fraction(1))

    def test_duplicate_test_on_path_is_scheme_error(self):
        x_test, _ = binary_tests()
        sample = binary_sample()
        scheme = Scheme({
            'n0': TestNode('n0', 's', 'x_test', {'x0': 'n1', 'x1': 'leaf'}),
            'n1': TestNode('n1', 's', 'x_test', {'x0': 'leaf', 'x1': 'leaf'}),
            'leaf': LeafNode('leaf'),
        }, 'n0')
        with self.assertRaises(SchemeError) as caught:
            make_engine((sample,), (x_test,), scheme, budget=100).run()
        self.assertEqual(caught.exception.location, {'node': 'n1', 'sample': 's',
                                                     'test': 'x_test'})

    def test_duplicate_test_without_budget_is_cutoff_not_error(self):
        x_test, _ = binary_tests()
        sample = binary_sample()
        scheme = Scheme({
            'n0': TestNode('n0', 's', 'x_test', {'x0': 'n1', 'x1': 'leaf'}),
            'n1': TestNode('n1', 's', 'x_test', {'x0': 'leaf', 'x1': 'leaf'}),
            'leaf': LeafNode('leaf'),
        }, 'n0')
        outcome = make_engine((sample,), (x_test,), scheme, budget=2).run()
        self.assertEqual(outcome.p_cutoff, Fraction(1, 2))
        self.assertEqual(outcome.p_leaf, Fraction(1, 2))

    def test_cycle_is_rejected_statically(self):
        x_test, _ = binary_tests()
        sample = binary_sample()
        scheme = Scheme({
            'n0': TestNode('n0', 's', 'x_test', {'x0': 'n1', 'x1': 'n1'}),
            'n1': TestNode('n1', 's', 'x_test', {'x0': 'n0', 'x1': 'n0'}),
        }, 'n0')
        with self.assertRaises(SchemeError):
            make_engine((sample,), (x_test,), scheme)

    def test_unknown_node_reference(self):
        x_test, _ = binary_tests()
        sample = binary_sample()
        scheme = Scheme({'n0': TestNode('n0', 's', 'x_test',
                                        {'x0': 'ghost', 'x1': 'ghost'})}, 'n0')
        with self.assertRaises(SchemeError):
            make_engine((sample,), (x_test,), scheme)


class InvarianceTests(unittest.TestCase):
    def test_shared_join_memoization_matches_reference(self):
        attrs = (Attribute('x', ('0', '1')), Attribute('y', ('a', 'b')))
        priors = (
            Factor(('x',), [(('0',), Fraction(1, 3)), (('1',), Fraction(2, 3))]),
            Factor(('y',), [(('a',), Fraction(1, 2)), (('b',), Fraction(1, 2))]),
        )
        sample = Sample('s', attrs, priors, ())
        tx = Test('tx', 2, (Reading('x0', (Condition({'x': '0'}),)),
                            Reading('x1', (Condition({'x': '1'}),))))
        ty = Test('ty', 3, (Reading('ya', (Condition({'y': 'a'}),)),
                            Reading('yb', (Condition({'y': 'b'}),))))
        tz = Test('tz', 4, (Reading('x0b', (Condition({'x': '0'}),)),
                            Reading('x1b', (Condition({'x': '1'}),))))
        classifier = Classifier('x', ('0', '1'), None,
                                identity_costs(('0', '1')))
        scheme = Scheme({
            'n0': TestNode('n0', 's', 'tx', {'x0': 'join', 'x1': 'n1'}),
            'n1': TestNode('n1', 's', 'ty', {'ya': 'join', 'yb': 'join'}),
            'join': TestNode('join', 's', 'tz',
                             {'x0b': 'leaf', 'x1b': 'leaf'}),
            'leaf': LeafNode('leaf'),
        }, 'n0')
        engine = InspectionEngine((('s', sample),),
                                  (('tx', tx), ('ty', ty), ('tz', tz)),
                                  (('s', classifier),), scheme, 100)
        assert_matches_reference(self, engine)
    def test_repartition_samples_keeps_results(self):
        x_test, partial = binary_tests()
        s1 = binary_sample('s1', prior_p=0.3, evidence=(Condition({'y': 'a'}),))
        s2 = binary_sample('s2', prior_p=0.8)

        def build(order):
            samples = tuple((sid, sample) for sid, sample in
                            sorted(((s1.sample_id, s1), (s2.sample_id, s2)),
                                   key=lambda pair: order.index(pair[0])))
            scheme = Scheme({
                'n0': TestNode('n0', 's1', 'x_test', {'x0': 'n1', 'x1': 'n1'}),
                'n1': TestNode('n1', 's2', 'partial',
                               {'low': 'leaf', 'high': 'leaf'}),
                'leaf': LeafNode('leaf'),
            }, 'n0')
            engine = InspectionEngine(
                samples, tuple((t.name, t) for t in (x_test, partial)),
                tuple((sample.sample_id,
                       Classifier('x', ('0', '1'), None, identity_costs(('0', '1'))))
                      for _, sample in samples),
                scheme, 50)
            return serialize(engine.run())

        self.assertEqual(build(['s1', 's2']), build(['s2', 's1']))

    def test_migrated_node_ids_keep_results(self):
        x_test, partial = binary_tests()
        sample = binary_sample(prior_p=0.3)

        def build(rename):
            scheme = Scheme({
                rename['n0']: TestNode(rename['n0'], 's', 'x_test',
                                       {'x0': rename['leaf'], 'x1': rename['n1']}),
                rename['n1']: TestNode(rename['n1'], 's', 'partial',
                                       {'low': rename['leaf'], 'high': rename['leaf']}),
                rename['leaf']: LeafNode(rename['leaf']),
            }, rename['n0'])
            return make_engine((sample,), (x_test, partial), scheme, budget=100).run()

        first = build({'n0': 'n0', 'n1': 'n1', 'leaf': 'leaf'})
        second = build({'n0': 'alpha', 'n1': 'beta', 'leaf': 'end'})
        self.assertEqual(dict(first.spend_pmf), dict(second.spend_pmf))
        self.assertEqual(first.expected_loss, second.expected_loss)
        self.assertEqual(first.p_leaf, second.p_leaf)
        self.assertEqual(first.p_cutoff, second.p_cutoff)

    def test_decimal_outputs_within_1e_9(self):
        x_test, _ = binary_tests()
        sample = binary_sample(prior_p=1 / 7)
        sample = Sample('s', sample.attributes, (
            Factor(('x',), [(('0',), Fraction(6, 7)), (('1',), Fraction(1, 7))]),
            Factor(('y',), [(('a',), Fraction(3, 5)), (('b',), Fraction(2, 5))]),
        ), sample.evidence)
        scheme = Scheme({'n0': TestNode('n0', 's', 'x_test',
                                        {'x0': 'leaf', 'x1': 'leaf'}),
                         'leaf': LeafNode('leaf')}, 'n0')
        payload_out = serialize(make_engine((sample,), (x_test,), scheme).run())
        for row in payload_out['spend_pmf']:
            fraction = Fraction(row['probability']['fraction'])
            self.assertLessEqual(abs(fraction - row['probability']['decimal']), 1e-9)


class ScalabilityTests(unittest.TestCase):
    def test_large_attribute_space_uses_local_conditions(self):
        # 12 个各有 8 个取值的属性，全赋值空间为 8^12；局部测试只读两个属性。
        names = [f'a{i}' for i in range(12)]
        attributes = tuple(Attribute(name, tuple(str(v) for v in range(8))) for name in names)
        priors = tuple(Factor((name,), [((str(v),), Fraction(1, 8)) for v in range(8)])
                       for name in names)
        sample = Sample('big', attributes, priors, (Condition({'a0': '1'}),))
        local_test = Test('local', 3, (
            Reading('lo', (Condition({'a0': ('0', '1', '2'),
                                      'a1': ('0', '1', '2', '3')}),)),
            Reading('hi', (Condition({'a0': ('3', '4', '5', '6', '7')}),
                           Condition({'a1': ('4', '5', '6', '7')}))),
        ))
        scheme = Scheme({
            'n0': TestNode('n0', 'big', 'local', {'lo': 'leaf', 'hi': 'leaf'}),
            'leaf': LeafNode('leaf'),
        }, 'n0')
        classifier = Classifier('a0', tuple(str(v) for v in range(8)), None,
                                identity_costs(tuple(str(v) for v in range(8))))
        engine = InspectionEngine((('big', sample),), (('local', local_test),),
                                  (('big', classifier),), scheme, 100)
        outcome = engine.run()
        self.assertEqual(outcome.p_leaf, Fraction(1))
        self.assertEqual(outcome.p_cutoff, Fraction(0))
        self.assertEqual(set(outcome.spend_pmf), {3})
        self.assertEqual(outcome.spend_pmf[3], Fraction(1))
        # 证据已把 a0 钉为 1，分类完全确定，误判损失为 0；
        # 读数 lo 要求 a1∈{0..3}，概率 1/2，hi 概率 1/2。
        self.assertEqual(outcome.expected_loss, Fraction(0))


class JsonTests(unittest.TestCase):
    def test_round_trip_payload(self):
        payload = {
            'budget': 10,
            'samples': [{
                'sample_id': 's',
                'attributes': [
                    {'name': 'x', 'values': ['0', '1']},
                    {'name': 'y', 'values': ['a', 'b']},
                ],
                'priors': [
                    {'scope': ['x'], 'table': {'0': '3/10', '1': '7/10'}},
                    {'scope': ['y'], 'table': {'a': 0.5, 'b': 0.5}},
                ],
                'evidence': [{'y': 'a'}],
            }],
            'tests': [{
                'name': 'xt', 'cost': 4,
                'readings': [
                    {'name': 'x0', 'any_of': [{'x': '0'}]},
                    {'name': 'x1', 'any_of': [{'x': '1'}]},
                ],
            }],
            'classifiers': [{
                'sample_id': 's', 'attribute': 'x',
                'costs': {'0': {'0': 0, '1': 2}, '1': {'0': 5, '1': 0}},
            }],
            'plan': {
                'root': 'n0',
                'nodes': [
                    {'id': 'n0', 'kind': 'test', 'sample': 's', 'test': 'xt',
                     'branches': {'x0': 'end', 'x1': 'end'}},
                    {'id': 'end', 'kind': 'leaf'},
                ],
            },
        }
        result = run_payload(payload)
        self.assertEqual(Fraction(result['probability_leaf']['fraction']), Fraction(1))
        self.assertEqual(Fraction(result['spend_pmf'][0]['probability']['fraction']),
                         Fraction(1))
        engine = load_problem(payload)
        pmf, loss, _, _ = brute_force(engine)
        self.assertEqual(Fraction(result['expected_misclassification_loss']['fraction']), loss)
        self.assertEqual(sum(pmf.values(), Fraction(0)), Fraction(1))

    def test_zero_budget_cuts_off_immediately(self):
        x_test, _ = binary_tests()
        sample = binary_sample()
        scheme = Scheme({'n0': TestNode('n0', 's', 'x_test',
                                        {'x0': 'leaf', 'x1': 'leaf'}),
                         'leaf': LeafNode('leaf')}, 'n0')
        outcome = make_engine((sample,), (x_test,), scheme, budget=0).run()
        self.assertEqual(outcome.p_cutoff, Fraction(1))
        self.assertEqual(outcome.p_leaf, Fraction(0))
        self.assertEqual(set(outcome.spend_pmf), {0})

    def test_null_budget_never_cuts_off(self):
        x_test, _ = binary_tests()
        sample = binary_sample()
        scheme = Scheme({'n0': TestNode('n0', 's', 'x_test',
                                        {'x0': 'leaf', 'x1': 'leaf'}),
                         'leaf': LeafNode('leaf')}, 'n0')
        engine = InspectionEngine(
            (('s', sample),), (('x_test', x_test),),
            (('s', Classifier('x', ('0', '1'), None, identity_costs(('0', '1')))),),
            scheme, None)
        outcome = engine.run()
        self.assertEqual(outcome.p_leaf, Fraction(1))
        self.assertEqual(outcome.p_cutoff, Fraction(0))

    def test_malformed_json_inputs_are_rejected(self):
        from reinspection.errors import SpecificationError
        good = {
            'budget': 1,
            'samples': [{
                'sample_id': 's',
                'attributes': [{'name': 'x', 'values': ['0', '1']}],
                'priors': [{'scope': ['x'], 'table': {'0': 1, '1': 0}}],
                'evidence': [],
            }],
            'tests': [{'name': 'xt', 'cost': 2, 'readings': [
                {'name': 'x0', 'any_of': [{'x': '0'}]},
                {'name': 'x1', 'any_of': [{'x': '1'}]}]}],
            'classifiers': [{'sample_id': 's', 'attribute': 'x',
                             'costs': {'0': {'0': 0, '1': 1}, '1': {'0': 1, '1': 0}}}],
            'plan': {'root': 'n0', 'nodes': [
                {'id': 'n0', 'kind': 'test', 'sample': 's', 'test': 'xt',
                 'branches': {'x0': 'e', 'x1': 'e'}},
                {'id': 'e', 'kind': 'leaf'}]},
        }
        bad_budget = dict(good, budget=-1)
        with self.assertRaises(SpecificationError):
            run_payload(bad_budget)
        bad_cost = json_loads_deep(good)
        bad_cost['tests'][0]['cost'] = 0
        with self.assertRaises(SpecificationError):
            run_payload(bad_cost)
        unknown_ref = json_loads_deep(good)
        unknown_ref['plan']['nodes'][0]['test'] = 'ghost'
        with self.assertRaises(SchemeError):
            run_payload(unknown_ref)


def json_loads_deep(value):
    import json
    return json.loads(json.dumps(value))


if __name__ == '__main__':
    unittest.main(verbosity=2)
