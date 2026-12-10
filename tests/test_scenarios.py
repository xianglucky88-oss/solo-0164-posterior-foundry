"""无放回场景补取特性的行为与数值验证。

运行：``python3 -m unittest discover -s tests -v``（在仓库根目录）。
这些测试同时是需求的可执行规约：独立穷举预言机、跨模式确定性、
查询隔离、耗尽与极少见场景、大组合空间流式抽取、快照恢复。
"""
import json
import math
import os
import random
import sys
import tempfile
import unittest
from itertools import product

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from posteriorfoundry.example import example
from posteriorfoundry.compile import compile_circuit
from posteriorfoundry.definition import Definition
from posteriorfoundry.domain import Variable
from posteriorfoundry.node import Leaf, Product, Mixture
from posteriorfoundry.inference.forward import forward
from posteriorfoundry.inference.condition import condition
from posteriorfoundry.inference.scenarios import (
    DEFAULT_CENSUS_BUDGET,
    QueryIdentityError,
    ScenarioExhausted,
    ScenarioRegistry,
    ScenarioSession,
    draw_scenarios,
    enumerate_scenarios,
    program_fingerprint,
)

TOL = 1e-10


# ---------------------------------------------------------------------------
# 独立穷举预言机（直接走前向电路，按完整赋值聚合所有分支路径）
# ---------------------------------------------------------------------------
def oracle_table(program, evidence=None):
    evidence = dict(evidence or {})
    trace = condition(program, evidence)
    log_z = trace.log_evidence
    varnames = tuple(program.variables)
    index = {n: {s: i for i, s in enumerate(program.variables[n].states)} for n in varnames}
    observed = trace.observed
    free = [n for n in varnames if n not in observed]
    table = {}
    for values in product(*(program.variables[n].states for n in free)):
        assignment = dict(evidence)
        assignment.update(dict(zip(free, values)))
        coords = {n: index[n][assignment[n]] for n in varnames}
        score = forward(program, coords)[-1]
        if score == float('-inf'):
            continue
        key = tuple(coords[n] for n in varnames)
        table[key] = (dict(assignment), math.exp(score - log_z))
    return table


def key_of(program, assignment):
    return tuple(program.variables[n].states.index(assignment[n]) for n in program.variables)


def assert_probabilities_match(testcase, program, deliveries, table, tol=TOL):
    """逐份核对 probability == W(a)/sum(W(未抽中))，并返回最大绝对误差。"""
    earlier = set()
    max_err = 0.0
    for delivery in deliveries:
        key = key_of(program, delivery.assignment)
        testcase.assertIn(key, table, f'delivery {delivery.assignment} not supported')
        remaining = [k for k in table if k not in earlier]  # 抽中前的未抽取集合（含本次）
        denominator = math.fsum(table[k][1] for k in remaining)
        expected = table[key][1] / denominator
        err = abs(delivery.probability - expected)
        max_err = max(max_err, err)
        testcase.assertLessEqual(
            err, tol,
            f'probability mismatch for {delivery.assignment}: reported={delivery.probability!r} '
            f'oracle={expected!r} err={err:.3e}')
        # scenario_probability 必须等于电路条件质量。
        testcase.assertAlmostEqual(delivery.scenario_probability, table[key][1],
                                   delta=max(tol, 1e-12))
        earlier.add(key)
    return max_err


def drain_and_verify(testcase, program, evidence, seed, **kwargs):
    session = ScenarioSession(program, 'q', evidence, seed=seed, **kwargs)
    deliveries = session.drain()
    table = oracle_table(program, evidence)
    keys = [key_of(program, d.assignment) for d in deliveries]
    testcase.assertEqual(len(keys), len(set(keys)), 'duplicate scenario delivered')
    testcase.assertEqual(set(keys), set(table), 'delivered set != supported set')
    testcase.assertTrue(deliveries[-1].exhausted, 'last delivery must report exhausted')
    testcase.assertTrue(session.exhausted)
    testcase.assertFalse(deliveries[-2].exhausted if len(deliveries) > 1 else False)
    with testcase.assertRaises(ScenarioExhausted):
        session.draw()
    max_err = assert_probabilities_match(testcase, program, deliveries, table)
    return session, deliveries, table, max_err


# ---------------------------------------------------------------------------
# 电路构造器
# ---------------------------------------------------------------------------
def disjoint_rare_circuit(eps):
    variables = (Variable('a', ('x', 'y')), Variable('b', ('p', 'q')))
    nodes = {
        'ac': Leaf('a', (1.0, 0.0)),
        'bc': Leaf('b', (1.0, 0.0)),
        'common': Product(('ac', 'bc')),
        'ar': Leaf('a', (0.0, 1.0)),
        'br': Leaf('b', (0.0, 1.0)),
        'rare': Product(('ar', 'br')),
        'root': Mixture(('common', 'rare'), (1.0 - eps, eps)),
    }
    return compile_circuit(Definition(variables, nodes, 'root'))


def shared_prefix_rare_circuit(eps):
    """罕见场景与常见场景共享前两个变量前缀，仅在第三个变量上不同。"""
    variables = (Variable('a', ('0', '1')), Variable('b', ('0', '1')),
                 Variable('c', ('0', '1')))
    nodes = {
        'ac': Leaf('a', (1.0, 0.0)),
        'bc': Leaf('b', (0.5, 0.5)),
        'cc': Leaf('c', (1.0, 0.0)),
        'common': Product(('ac', 'bc', 'cc')),
        'ar': Leaf('a', (1.0, 0.0)),
        'br': Leaf('b', (1.0, 0.0)),
        'cr': Leaf('c', (0.0, 1.0)),
        'rare': Product(('ar', 'br', 'cr')),
        'root': Mixture(('common', 'rare'), (1.0 - eps, eps)),
    }
    return compile_circuit(Definition(variables, nodes, 'root'))


def big_product_circuit(k):
    variables = tuple(Variable(f'v{i}', ('0', '1')) for i in range(k))
    nodes = {f'l{i}': Leaf(f'v{i}', (0.7, 0.3)) for i in range(k)}
    nodes['root'] = Product(tuple(f'l{i}' for i in range(k)))
    return compile_circuit(Definition(variables, nodes, 'root'))


def overlapping_branch_circuit():
    """两个混合分支都能生成同一组赋值，权重必须汇总（示例电路的加强版）。"""
    variables = (Variable('x', ('a', 'b')), Variable('y', ('p', 'q')))
    nodes = {
        'x1': Leaf('x', (0.9, 0.1)),
        'y1': Leaf('y', (0.8, 0.2)),
        'branch1': Product(('x1', 'y1')),
        'x2': Leaf('x', (0.2, 0.8)),
        'y2': Leaf('y', (0.3, 0.7)),
        'branch2': Product(('x2', 'y2')),
        'root': Mixture(('branch1', 'branch2'), (0.5, 0.5)),
    }
    return compile_circuit(Definition(variables, nodes, 'root'))


def random_small_circuit(rng):
    """随机生成小规模合法电路（含零概率状态与零混合权重）。"""
    k = rng.randint(2, 4)
    nstates = rng.choice((2, 3))
    variables = tuple(Variable(f'v{i}', tuple(f's{j}' for j in range(nstates))) for i in range(k))
    nodes = {}

    def make_row():
        row = [rng.random() for _ in range(nstates)]
        if rng.random() < 0.3:  # 允许某个状态零质量
            row[rng.randrange(nstates)] = 0.0
        total = sum(row)
        return tuple(v / total for v in row)

    if rng.random() < 0.5:
        leaf_names = []
        for i in range(k):
            name = f'leaf{i}'
            nodes[name] = Leaf(f'v{i}', make_row())
            leaf_names.append(name)
        nodes['root'] = Product(tuple(leaf_names))
    else:
        # 两个同作用域分支：各自是覆盖全部变量的乘积，使用不同叶表。
        branch_names = []
        for b in range(2):
            names = []
            for i in range(k):
                name = f'b{b}_leaf{i}'
                nodes[name] = Leaf(f'v{i}', make_row())
                names.append(name)
            bname = f'branch{b}'
            nodes[bname] = Product(tuple(names))
            branch_names.append(bname)
        w = [rng.random(), rng.random()]
        w = tuple(v / sum(w) for v in w)
        if rng.random() < 0.2:
            w = (1.0, 0.0)
        nodes['root'] = Mixture(tuple(branch_names), w)
    return compile_circuit(Definition(variables, nodes, 'root'))


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------
class TestExampleMergedScenarios(unittest.TestCase):
    def setUp(self):
        self.program = example()

    def test_tone_bright_has_four_distinct_scenarios_with_merged_weights(self):
        table = oracle_table(self.program, {'tone': 'bright'})
        self.assertEqual(set(table), {
            key_of(self.program, {'tone': 'bright', 'surface': 'smooth', 'shape': 'round'}),
            key_of(self.program, {'tone': 'bright', 'surface': 'smooth', 'shape': 'long'}),
            key_of(self.program, {'tone': 'bright', 'surface': 'rough', 'shape': 'round'}),
            key_of(self.program, {'tone': 'bright', 'surface': 'rough', 'shape': 'long'}),
        })
        # 同一赋值由 high 与 low 两条混合路径共同支持：
        # 0.6*.85*.9*.3 + 0.4*.25*.2*.3 = 0.1437；证据概率 Z=0.61。
        key = key_of(self.program, {'tone': 'bright', 'surface': 'smooth', 'shape': 'round'})
        self.assertAlmostEqual(table[key][1], 0.1437 / 0.61, delta=1e-12)

    def test_drain_many_seeds_matches_oracle_and_tolerance(self):
        for seed in (0, 1, 2, 7, 42, 12345, 999999):
            with self.subTest(seed=seed):
                _, deliveries, table, max_err = drain_and_verify(
                    self, self.program, {'tone': 'bright'}, seed)
                self.assertLess(max_err, 1e-12)

    def test_no_evidence_drains_eight_scenarios(self):
        _, deliveries, table, _ = drain_and_verify(self, self.program, None, seed=2026)
        self.assertEqual(len(deliveries), 8)
        self.assertEqual(len(table), 8)


class TestProbabilityAccuracy(unittest.TestCase):
    def test_overlapping_branches_all_seeds(self):
        program = overlapping_branch_circuit()
        table = oracle_table(program, None)
        self.assertEqual(len(table), 4)
        for seed in range(12):
            with self.subTest(seed=seed):
                _, deliveries, _, max_err = drain_and_verify(self, program, None, seed)
                self.assertLessEqual(max_err, TOL)

    def test_random_circuits_fuzz(self):
        rng = random.Random(164)
        for case in range(40):
            program = random_small_circuit(rng)
            evidence = {}
            # 随机固定一个变量的状态，覆盖条件查询。
            if rng.random() < 0.6:
                name = rng.choice(tuple(program.variables))
                evidence[name] = rng.choice(program.variables[name].states)
            seed = rng.randrange(1 << 30)
            with self.subTest(case=case, evidence=evidence, seed=seed):
                try:
                    table = oracle_table(program, evidence)
                except ValueError:
                    # 零质量证据必须被拒绝，而不是产出空场景流。
                    with self.assertRaises(ValueError):
                        ScenarioSession(program, 'q', evidence, seed=seed)
                    continue
                if not table:
                    with self.assertRaises(ValueError):
                        ScenarioSession(program, 'q', evidence, seed=seed)
                    continue
                _, deliveries, _, max_err = drain_and_verify(
                    self, program, evidence, seed)
                self.assertLessEqual(max_err, TOL)


class TestDeterminismAcrossModes(unittest.TestCase):
    def _sequence(self, program, evidence, seed, count):
        session = ScenarioSession(program, 'q', evidence, seed=seed)
        return [d.to_dict() for d in session.take(count)]

    def test_oneshot_equals_stepwise(self):
        program = example()
        for evidence in ({'tone': 'bright'}, {'surface': 'smooth'}, None):
            for seed in (1, 7, 42):
                with self.subTest(evidence=evidence, seed=seed):
                    one_shot = [d.to_dict() for d in
                                draw_scenarios(program, evidence, seed=seed, count=6,
                                               query_id='q')]
                    stepwise = []
                    session = ScenarioSession(program, 'q', evidence, seed=seed)
                    for _ in range(6):
                        d = session.draw_or_none()
                        if d is None:
                            break
                        stepwise.append(d.to_dict())
                    self.assertEqual(one_shot, stepwise)

    def test_save_restore_midstream_identical(self):
        program = overlapping_branch_circuit()
        evidence = None
        seed = 123
        total = 4
        reference = [d.to_dict() for d in
                     ScenarioSession(program, 'q', evidence, seed=seed).drain()]
        session = ScenarioSession(program, 'q', evidence, seed=seed)
        first = session.take(2)
        state_json = session.to_json()
        restored = ScenarioSession.from_json(program, state_json)
        rest = restored.take(total - 2)
        combined = [d.to_dict() for d in (*first, *rest)]
        self.assertEqual(combined, reference)
        # 状态本身 JSON 可序列化。
        json.loads(state_json)

    def test_file_save_load_identical(self):
        program = example()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'session.json')
            session = ScenarioSession(program, 'q', {'tone': 'bright'}, seed=5)
            first = session.take(3)
            session.save(path)
            restored = ScenarioSession.load(path, program)
            rest = restored.take(10)
            full = [d.to_dict() for d in (*first, *rest)]
            reference = [d.to_dict() for d in
                         ScenarioSession(program, 'q', {'tone': 'bright'}, seed=5).drain()]
            self.assertEqual(full, reference)

    def test_registry_interleaving_and_restore_match_isolated(self):
        program = example()
        identities = [
            ('qa', {'tone': 'bright'}, 101),
            ('qb', {'surface': 'smooth'}, 202),
            ('qc', None, 303),
        ]
        # 参考：每份查询独立一次取完。
        reference = {}
        for qid, evidence, seed in identities:
            reference[qid] = [d.to_dict() for d in
                              ScenarioSession(program, qid, evidence, seed=seed).drain()]

        registry = ScenarioRegistry(program, model_version='mv-1')
        for qid, evidence, seed in identities:
            registry.register(qid, evidence, seed=seed)
        # 交错补取：每轮各取 1，多轮。
        collected = {qid: [] for qid, _, _ in identities}
        for _ in range(3):
            for qid, _, _ in identities:
                for d in registry.draw(qid, 1):
                    collected[qid].append(d.to_dict())
        snapshot = registry.to_json()
        restored = ScenarioRegistry.from_json(program, snapshot)
        for qid, _, _ in identities:
            for d in restored.draw(qid, 100):
                collected[qid].append(d.to_dict())
        for qid, _, _ in identities:
            self.assertEqual(collected[qid], reference[qid], msg=f'query {qid}')
        # 所有答复都带正确查询身份。
        for qid in collected:
            self.assertTrue(all(d['query_id'] == qid for d in collected[qid]))

    def test_registry_snapshot_roundtrip_object(self):
        program = example()
        registry = ScenarioRegistry(program, model_version='mv-x')
        registry.register('a', {'tone': 'bright'}, seed=1)
        registry.register('b', {'shape': 'round'}, seed=2)
        registry.draw('a', 1)
        state = registry.state()
        again = ScenarioRegistry.restore(program, json.loads(json.dumps(state)))
        self.assertEqual(again.query_ids(), ('a', 'b'))
        self.assertEqual(again.status('a')['delivered'], 1)
        self.assertEqual(again.status('b')['delivered'], 0)

    def test_pickle_and_deepcopy_recovery(self):
        import copy
        import pickle
        program = example()
        session = ScenarioSession(program, 'q', {'tone': 'bright'}, seed=7)
        first = session.take(2)
        restored = pickle.loads(pickle.dumps(session))
        combined = [d.to_dict() for d in (*first, *restored.drain())]
        reference = [d.to_dict() for d in
                     ScenarioSession(program, 'q', {'tone': 'bright'}, seed=7).drain()]
        self.assertEqual(combined, reference)
        copied = copy.deepcopy(session)
        self.assertEqual([d.to_dict() for d in copied.drain()],
                         [d.to_dict() for d in session.drain()])

    def test_fingerprint_detects_model_change(self):
        p1 = example()
        p2 = overlapping_branch_circuit()
        self.assertNotEqual(program_fingerprint(p1), program_fingerprint(p2))
        session = ScenarioSession(p1, 'q', None, seed=1)
        with self.assertRaises(QueryIdentityError):
            ScenarioSession.from_state(p2, session.state())
        registry = ScenarioRegistry(p1)
        registry.register('q', None, seed=1)
        with self.assertRaises(QueryIdentityError):
            ScenarioRegistry.restore(p2, registry.state())


class TestQueryIdentityAndIsolation(unittest.TestCase):
    def test_queries_independent_and_early_exhaustion_isolated(self):
        program = example()
        registry = ScenarioRegistry(program, model_version='v')
        registry.register('fast', {'tone': 'bright'}, seed=1)   # 4 场景
        registry.register('slow', None, seed=2)                # 8 场景
        fast = registry.draw('fast', 100)
        self.assertEqual(len(fast), 4)
        self.assertTrue(fast[-1].exhausted)
        self.assertTrue(registry.status('fast')['exhausted'])
        # slow 不受影响：与全新独立会话一致。
        slow_first = registry.draw('slow', 3)
        ref = [d.to_dict() for d in ScenarioSession(program, 'slow', None, seed=2).take(3)]
        self.assertEqual([d.to_dict() for d in slow_first], ref)
        slow_rest = registry.draw('slow', 100)
        self.assertEqual(len(slow_rest), 5)
        self.assertTrue(slow_rest[-1].exhausted)
        self.assertTrue(registry.status('slow')['exhausted'])
        self.assertEqual(len(slow_first) + len(slow_rest), 8)
        # 已耗尽查询再次抽取给出明确异常，不影响 slow。
        with self.assertRaises(ScenarioExhausted):
            registry.draw_one('fast')
        # fast 的耗尽状态在整个过程中保持。
        self.assertTrue(registry.status('fast')['exhausted'])
        self.assertEqual(registry.status('fast')['delivered'], 4)

    def test_identity_mismatch_rejected(self):
        program = example()
        registry = ScenarioRegistry(program, model_version='v')
        registry.register('q', {'tone': 'bright'}, seed=1)
        with self.assertRaises(QueryIdentityError):
            registry.register('q', {'tone': 'dull'}, seed=1)
        with self.assertRaises(QueryIdentityError):
            registry.register('q', {'tone': 'bright'}, seed=2)
        # 相同身份重复登记返回同一会话。
        again = registry.register('q', {'tone': 'bright'}, seed=1)
        self.assertIs(again, registry.get('q'))

    def test_take_many_tags_and_order(self):
        program = example()
        registry = ScenarioRegistry(program)
        registry.register('a', {'tone': 'bright'}, seed=7)
        registry.register('b', {'shape': 'round'}, seed=8)
        deliveries = registry.take_many((('a', 1), ('b', 2), ('a', 1)))
        self.assertEqual([d.query_id for d in deliveries], ['a', 'b', 'b', 'a'])
        self.assertEqual([d.ordinal for d in deliveries if d.query_id == 'a'], [1, 2])
        self.assertEqual([d.ordinal for d in deliveries if d.query_id == 'b'], [1, 2])


class TestExhaustionAndRareScenarios(unittest.TestCase):
    def test_disjoint_rare_branch_never_false_exhausted(self):
        for eps in (1e-6, 1e-9, 1e-12, 1e-20):
            with self.subTest(eps=eps):
                program = disjoint_rare_circuit(eps)
                table = oracle_table(program, None)
                self.assertEqual(len(table), 2)
                session = ScenarioSession(program, 'q', None, seed=1)
                first = session.draw()
                self.assertEqual(first.assignment, {'a': 'x', 'b': 'p'})
                self.assertFalse(first.exhausted, 'common delivered but rare remains')
                self.assertFalse(session.exhausted)
                second = session.draw()
                self.assertEqual(second.assignment, {'a': 'y', 'b': 'q'})
                self.assertTrue(second.exhausted)
                self.assertAlmostEqual(second.probability, 1.0, delta=1e-12)
                self.assertAlmostEqual(second.scenario_probability, eps,
                                       delta=max(eps * 1e-6, 1e-300))
                with self.assertRaises(ScenarioExhausted):
                    session.draw()
                assert_probabilities_match(self, program, [first, second], table)

    def test_shared_prefix_rare_survives_common_draws(self):
        for eps in (1e-6, 1e-9, 1e-12):
            with self.subTest(eps=eps):
                program = shared_prefix_rare_circuit(eps)
                table = oracle_table(program, None)
                self.assertEqual(len(table), 3)
                _, deliveries, _, max_err = drain_and_verify(self, program, None, seed=11)
                rare = [d for d in deliveries if d.assignment ==
                        {'a': '0', 'b': '0', 'c': '1'}]
                self.assertEqual(len(rare), 1, 'rare scenario must be delivered exactly once')
                self.assertLessEqual(max_err, TOL)

    def test_exhausted_reported_after_all_supported_for_many_seeds(self):
        program = overlapping_branch_circuit()
        for seed in range(30):
            with self.subTest(seed=seed):
                _, deliveries, table, _ = drain_and_verify(self, program, None, seed)
                self.assertEqual(len(deliveries), len(table))

    def test_full_evidence_single_scenario(self):
        program = example()
        evidence = {'tone': 'bright', 'surface': 'smooth', 'shape': 'round'}
        session = ScenarioSession(program, 'q', evidence, seed=1)
        delivery = session.draw()
        self.assertEqual(delivery.assignment, evidence)
        self.assertEqual(delivery.probability, 1.0)
        self.assertTrue(delivery.exhausted)
        with self.assertRaises(ScenarioExhausted):
            session.draw()

    def test_zero_evidence_rejected(self):
        # 证据与电路零质量分支冲突：构造一个确定性电路并观测不可能状态组合。
        program = disjoint_rare_circuit(1e-12)
        with self.assertRaises(ValueError):
            ScenarioSession(program, 'q', {'a': 'y', 'b': 'p'}, seed=1)


class TestLargeSpaceStreaming(unittest.TestCase):
    def test_huge_space_draws_unique_without_full_enumeration(self):
        program = big_product_circuit(24)  # 2^24 ≈ 16.7M
        session = ScenarioSession(program, 'big', None, seed=99)
        deliveries = session.take(40)
        self.assertEqual(len(deliveries), 40)
        keys = [key_of(program, d.assignment) for d in deliveries]
        self.assertEqual(len(set(keys)), 40)
        # 普查预算远小于组合数：不得枚举全部赋值（内部普查直接判定超预算）。
        self.assertTrue(session._census_oversized)
        self.assertIsNone(session._census)
        for d in deliveries:
            self.assertGreater(d.probability, 0.0)
            self.assertLessEqual(d.probability, 1.0)
        self.assertFalse(session.exhausted)

    def test_medium_space_probabilities_against_oracle(self):
        program = big_product_circuit(12)  # 4096 组合，预言机可枚举
        table = oracle_table(program, None)
        self.assertEqual(len(table), 4096)
        session = ScenarioSession(program, 'm', None, seed=7)
        deliveries = session.take(25)
        assert_probabilities_match(self, program, deliveries, table)
        # 会话走的是精确场景表引擎。
        self.assertIsNotNone(session._census)

    def test_very_large_space_is_fast(self):
        program = big_product_circuit(30)  # 2^30
        session = ScenarioSession(program, 'huge', None, seed=3)
        import time
        start = time.perf_counter()
        deliveries = session.take(20)
        elapsed = time.perf_counter() - start
        self.assertEqual(len(deliveries), 20)
        self.assertLess(elapsed, 10.0, f'streaming draw too slow: {elapsed:.2f}s')


class TestStreamingEngineForced(unittest.TestCase):
    """census_budget=0 强制走大空间残差流式引擎，验证同一套不变量。"""

    def test_example_and_rare_circuits(self):
        program = example()
        for evidence in ({'tone': 'bright'}, {'surface': 'smooth'}, None):
            for seed in (1, 7, 42):
                with self.subTest(evidence=evidence, seed=seed):
                    _, deliveries, table, max_err = drain_and_verify(
                        self, program, evidence, seed, census_budget=0)
                    self.assertLessEqual(max_err, TOL)
        for eps in (1e-6, 1e-9, 1e-12):
            with self.subTest(shared_eps=eps):
                program_rare = shared_prefix_rare_circuit(eps)
                _, deliveries, _, max_err = drain_and_verify(
                    self, program_rare, None, seed=11, census_budget=0)
                self.assertLessEqual(max_err, TOL)
                rare = [d for d in deliveries if d.assignment ==
                        {'a': '0', 'b': '0', 'c': '1'}]
                self.assertEqual(len(rare), 1)
                self.assertAlmostEqual(rare[0].probability, 1.0, delta=1e-9)

    def test_random_fuzz_streaming(self):
        rng = random.Random(2026)
        for case in range(25):
            program = random_small_circuit(rng)
            evidence = {}
            if rng.random() < 0.6:
                name = rng.choice(tuple(program.variables))
                evidence[name] = rng.choice(program.variables[name].states)
            try:
                table = oracle_table(program, evidence)
            except ValueError:
                continue
            if not table:
                continue
            seed = rng.randrange(1 << 30)
            with self.subTest(case=case):
                _, deliveries, _, max_err = drain_and_verify(
                    self, program, evidence, seed, census_budget=0)
                self.assertLessEqual(max_err, TOL)

    def test_streaming_restore_identical(self):
        program = overlapping_branch_circuit()
        session = ScenarioSession(program, 'q', None, seed=321, census_budget=0)
        first = session.take(2)
        restored = ScenarioSession.from_json(program, session.to_json())
        rest = restored.take(2)
        self.assertTrue(restored._census_oversized)
        combined = [d.to_dict() for d in (*first, *rest)]
        reference = [d.to_dict() for d in
                     ScenarioSession(program, 'q', None, seed=321,
                                     census_budget=0).drain()]
        self.assertEqual(combined, reference)


class TestPublicApiAndCli(unittest.TestCase):
    def test_convenience_function(self):
        program = example()
        deliveries = draw_scenarios(program, {'tone': 'bright'}, seed=7, count=3,
                                    query_id='qi')
        self.assertEqual(len(deliveries), 3)
        self.assertTrue(all(d.query_id == 'qi' for d in deliveries))
        self.assertEqual(len({key_of(program, d.assignment) for d in deliveries}), 3)

    def test_enumerate_budget_guard(self):
        program = big_product_circuit(20)
        with self.assertRaises(ValueError):
            enumerate_scenarios(program, None, budget=100)
        records = enumerate_scenarios(program, {'v0': '0'}, budget=1 << 20)
        # v0 固定后剩 19 个二元变量。
        self.assertEqual(len(records), 1 << 19)

    def test_delivery_dict_and_index_access(self):
        program = example()
        d = draw_scenarios(program, {'tone': 'bright'}, seed=1, count=1)[0]
        self.assertEqual(d['probability'], d.probability)
        self.assertEqual(d['scenario'], d.assignment)
        self.assertEqual(d['query'], d.query_id)
        self.assertEqual(d['exhausted'], d.exhausted)
        self.assertIn('probability', d.keys())
        self.assertEqual(d.to_dict()['conditional_probability'], d.probability)

    def test_invalid_arguments(self):
        program = example()
        with self.assertRaises(ValueError):
            ScenarioSession(program, '').draw()
        with self.assertRaises(ValueError):
            ScenarioSession(program, 'q', None, seed=1).take(-1)
        with self.assertRaises(ValueError):
            ScenarioSession(program, 'q', None, seed=1).take(True)  # bool 不是 count
        with self.assertRaises(ValueError):
            ScenarioSession(program, 'q', {'unknown': 'x'}, seed=1)
        with self.assertRaises(ValueError):
            ScenarioSession(program, 'q', {'tone': 'nope'}, seed=1)

    def test_dropin_sampler_module_reexport(self):
        from posteriorfoundry.inference.sampling import samples_without_replacement
        program = example()
        assignments = list(samples_without_replacement(
            program, {'tone': 'bright'}, 4, random.Random(7)))
        self.assertEqual(len(assignments), 4)
        keys = [key_of(program, a) for a in assignments]
        self.assertEqual(len(set(keys)), 4)
        # 与带种子的会话序列一致（同一引擎、同一 RNG 流）。
        session = ScenarioSession(program, 'samples', {'tone': 'bright'},
                                 rng=random.Random(7))
        expected = [d.assignment for d in session.take(4)]
        self.assertEqual(assignments, expected)

    def test_cli_recheck_workflow(self):
        import subprocess
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        proc = subprocess.run([sys.executable, '-B', '-m', 'posteriorfoundry', 'recheck'],
                              cwd=root, capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload['workflow'], 'recheck')
        result = payload['result']
        self.assertEqual(len(result['deliveries']), 8)
        exhausted = [d for d in result['deliveries'] if d['exhausted']]
        self.assertEqual({d['query_id'] for d in exhausted},
                         {'review-tone', 'review-surface'})
        self.assertEqual(len(exhausted), 2)
        for qid, status in result['queries'].items():
            self.assertTrue(status['exhausted'], qid)
            self.assertEqual(status['delivered'], 4)


if __name__ == '__main__':
    unittest.main(verbosity=2)
