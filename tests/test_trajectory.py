"""轨迹联合训练子系统的行为与数值契约测试（仅标准库，unittest 可直接运行）。

运行：
    python3 -B -m unittest discover -s tests -v
或：
    python3 -B tests/test_trajectory.py
"""
import os
import sys
import time
import unittest
from itertools import product
from math import exp, log

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE not in sys.path:
    sys.path.insert(0, WORKSPACE)

from posteriorfoundry import (  # noqa: E402
    Variable, Leaf, Product, Mixture, Definition, compile_circuit, log_likelihood,
)
from posteriorfoundry.logmath import ZERO, logsumexp  # noqa: E402
from posteriorfoundry.trajectory import (  # noqa: E402
    Segment, StationShard, TrajectorySet,
    assemble_trajectories, resolve_boundary_evidence,
    CircuitFactorModel, TrajectoryTrainer, accumulate_batches,
    train_joint_trajectories,
    DuplicateSegmentError, MissingSegmentError, DeclaredCountMismatchError,
    TrajectoryImpossibleError, HandoverConflictError,
    forward_backward, enumerate_trajectory_log_z,
    centralized_nll, finite_difference_gradients, max_abs_error,
    build_demo_circuit, build_demo_payload, build_model, run_self_check,
)

STATE = ('a', 'b')
READING = ('x', 'y')


def small_circuit():
    """带入口耦合、混合分支与结构零选项的小型共享段电路。"""
    variables = (
        Variable('entry', STATE),
        Variable('exit', STATE),
        Variable('reading', READING),
    )
    nodes = {
        'e0': Leaf('entry', (0.80, 0.20)),
        'x0': Leaf('exit', (0.90, 0.10)),
        'r0': Leaf('reading', (0.85, 0.15)),
        'e1': Leaf('entry', (0.25, 0.75)),
        # x1 的第一个状态是结构零。
        'x1': Leaf('exit', (0.00, 1.00)),
        'r1': Leaf('reading', (0.20, 0.80)),
        'p0': Product(('e0', 'x0', 'r0')),
        'p1': Product(('e1', 'x1', 'r1')),
        'root': Mixture(('p0', 'p1'), (0.65, 0.35)),
    }
    return compile_circuit(Definition(variables, nodes, 'root'))


def small_payload():
    """三条轨迹、两种分站、段到达顺序打乱、若干交接缺记/已知。"""
    return {
        'station-alpha': [
            {'trajectory_id': 'A', 'segment_number': 2, 'declared_count': 3,
             'station': 'station-alpha', 'readings': {'reading': 'y'},
             'entry_state': 'a', 'exit_state': 'b'},
            {'trajectory_id': 'A', 'segment_number': 1, 'declared_count': 3,
             'station': 'station-alpha', 'readings': {'reading': 'x'},
             'exit_state': 'a'},
        ],
        'station-beta': [
            {'trajectory_id': 'A', 'segment_number': 3, 'declared_count': 3,
             'station': 'station-beta', 'readings': {'reading': 'x'}},
            {'trajectory_id': 'B', 'segment_number': 2, 'declared_count': 2,
             'station': 'station-beta', 'readings': {'reading': 'x'},
             'exit_state': 'a'},
            {'trajectory_id': 'B', 'segment_number': 1, 'declared_count': 2,
             'station': 'station-beta', 'readings': {'reading': 'y'},
             'entry_state': 'b'},
            {'trajectory_id': 'C', 'segment_number': 1, 'declared_count': 1,
             'station': 'station-beta', 'readings': {'reading': 'x'},
             'exit_state': 'a'},
        ],
    }


def brute_force_reference(model, payload, z):
    """完全独立的集中参考：枚举边界序列，并用公开 log_likelihood 评电路。"""
    dataset = assemble_trajectories(payload)
    runtime, vector = model.runtime_program(z)
    log_pi, _ = model.initial_log_probs(vector)
    total = 0.0
    losses = {}
    for trajectory in dataset.trajectories:
        evidence = resolve_boundary_evidence(trajectory, model.state_names)
        ranges = [range(model.state_count) if known is None else (known,)
                  for known in evidence]
        path_logs = []
        for sequence in product(*ranges):
            weight = log_pi[sequence[0]]
            if weight == ZERO:
                continue
            for t, segment in enumerate(trajectory.segments):
                a, b = sequence[t], sequence[t + 1]
                state_a = model.state_names[a]
                state_b = model.state_names[b]
                full_evidence = dict(segment.readings)
                full_evidence[model.exit_variable] = state_b
                if model.entry_variable is not None:
                    full_evidence[model.entry_variable] = state_a
                cell = log_likelihood(runtime, full_evidence)
                if model.conditional_entry and model.entry_variable is not None:
                    cell -= log_likelihood(runtime, {model.entry_variable: state_a})
                if cell == ZERO:
                    weight = ZERO
                    break
                weight += cell
            if weight != ZERO:
                path_logs.append(weight)
        log_z = logsumexp(path_logs)
        if log_z == ZERO:
            raise TrajectoryImpossibleError('brute reference: no explanation',
                                            trajectory.trajectory_id)
        losses[trajectory.trajectory_id] = -log_z
        total += -log_z
    return total, losses


class TestOrderingAndValidation(unittest.TestCase):
    def test_station_map_order_and_canonical_sequence(self):
        dataset = assemble_trajectories(small_payload())
        self.assertEqual([t.trajectory_id for t in dataset.trajectories],
                         ['A', 'B', 'C'])
        traj_a = dataset.by_id()['A']
        self.assertEqual([s.segment_number for s in traj_a.segments], [1, 2, 3])
        self.assertEqual(traj_a.declared_count, 3)
        # 交接点证据按相邻段共享关系汇总。
        evidence = resolve_boundary_evidence(traj_a, STATE)
        self.assertEqual(evidence, (None, 0, 1, None))

    def test_flat_shuffled_and_station_shard_forms_match(self):
        station_map = small_payload()
        from posteriorfoundry.trajectory.data import iter_segments
        flat = list(iter_segments(station_map))
        # 故意打乱到达顺序。
        flat_shuffled = list(reversed(flat))
        ds_flat = assemble_trajectories(flat_shuffled)
        ds_map = assemble_trajectories(station_map)
        for tid in ('A', 'B', 'C'):
            self.assertEqual(
                [s.segment_number for s in ds_flat.by_id()[tid].segments],
                [s.segment_number for s in ds_map.by_id()[tid].segments])
        shards = [StationShard(station, tuple(
            Segment(trajectory_id=r['trajectory_id'],
                    segment_number=r['segment_number'],
                    declared_count=r['declared_count'],
                    readings=r['readings'], station=station,
                    entry_state=r.get('entry_state'),
                    exit_state=r.get('exit_state'))
            for r in records)) for station, records in station_map.items()]
        ds_shards = assemble_trajectories(shards)
        self.assertEqual({t.trajectory_id for t in ds_shards}, {'A', 'B', 'C'})

    def test_trajectory_mapping_form(self):
        payload = {
            'T1': {'declared_count': 2, 'initial_state': 'a',
                   'segments': [
                       {'segment_number': 2, 'readings': {'reading': 'y'}},
                       {'segment_number': 1, 'readings': {'reading': 'x'}},
                   ]},
        }
        dataset = assemble_trajectories(payload)
        traj = dataset.by_id()['T1']
        self.assertEqual([s.segment_number for s in traj.segments], [1, 2])
        evidence = resolve_boundary_evidence(traj, STATE)
        self.assertEqual(evidence[0], 0)

    def test_zero_based_auto_detect(self):
        records = [
            {'trajectory_id': 'Z', 'segment_number': 0, 'declared_count': 2,
             'readings': {'reading': 'x'}},
            {'trajectory_id': 'Z', 'segment_number': 1, 'declared_count': 2,
             'readings': {'reading': 'y'}},
        ]
        dataset = assemble_trajectories(records)
        self.assertEqual(len(dataset.by_id()['Z']), 2)
        with self.assertRaises(MissingSegmentError):
            assemble_trajectories(records, numbering='one_based')

    def test_duplicate_segment_raises_with_trajectory_id(self):
        payload = [
            {'trajectory_id': 'DUP', 'segment_number': 1, 'declared_count': 2,
             'readings': {'reading': 'x'}},
            {'trajectory_id': 'DUP', 'segment_number': 1, 'declared_count': 2,
             'readings': {'reading': 'y'}},
            {'trajectory_id': 'DUP', 'segment_number': 2, 'declared_count': 2,
             'readings': {'reading': 'x'}},
        ]
        with self.assertRaises(DuplicateSegmentError) as ctx:
            assemble_trajectories(payload)
        self.assertEqual(ctx.exception.trajectory_id, 'DUP')
        self.assertIn('DUP', str(ctx.exception))
        self.assertIn('(1,)', str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_missing_segment_raises_with_trajectory_id(self):
        payload = [
            {'trajectory_id': 'MISS', 'segment_number': 1, 'declared_count': 3,
             'readings': {'reading': 'x'}},
            {'trajectory_id': 'MISS', 'segment_number': 3, 'declared_count': 3,
             'readings': {'reading': 'x'}},
        ]
        with self.assertRaises(MissingSegmentError) as ctx:
            assemble_trajectories(payload)
        self.assertEqual(ctx.exception.trajectory_id, 'MISS')
        self.assertIn('MISS', str(ctx.exception))
        self.assertIn('(2,)', str(ctx.exception))

    def test_declared_count_mismatch(self):
        payload = [
            {'trajectory_id': 'CNT', 'segment_number': 1, 'declared_count': 2,
             'readings': {'reading': 'x'}},
            {'trajectory_id': 'CNT', 'segment_number': 2, 'declared_count': 3,
             'readings': {'reading': 'x'}},
        ]
        with self.assertRaises(DeclaredCountMismatchError) as ctx:
            assemble_trajectories(payload)
        self.assertIn('CNT', str(ctx.exception))

    def test_conflicting_handover_raises(self):
        payload = [
            {'trajectory_id': 'CONF', 'segment_number': 1, 'declared_count': 2,
             'readings': {'reading': 'x'}, 'exit_state': 'a'},
            {'trajectory_id': 'CONF', 'segment_number': 2, 'declared_count': 2,
             'readings': {'reading': 'y'}, 'entry_state': 'b'},
        ]
        dataset = assemble_trajectories(payload)
        with self.assertRaises(HandoverConflictError) as ctx:
            resolve_boundary_evidence(dataset.by_id()['CONF'], STATE)
        self.assertEqual(ctx.exception.trajectory_id, 'CONF')
        self.assertIn('CONF', str(ctx.exception))

    def test_empty_payload_rejected(self):
        with self.assertRaises(ValueError):
            assemble_trajectories([])

    def test_integer_identity_and_station_preserved(self):
        payload = {
            7: [
                {'trajectory_id': 7, 'segment_number': 1, 'declared_count': 2,
                 'station': 101, 'readings': {'reading': 'x'}},
                {'trajectory_id': 7, 'segment_number': 2, 'declared_count': 2,
                 'station': 102, 'readings': {'reading': 'y'}},
            ],
            12: [
                {'trajectory_id': 12, 'segment_number': 1, 'declared_count': 1,
                 'station': 101, 'readings': {'reading': 'x'}},
            ],
        }
        dataset = assemble_trajectories(payload)
        self.assertEqual([t.trajectory_id for t in dataset.trajectories], [7, 12])
        self.assertIn(7, dataset.by_id())
        self.assertEqual(dataset.stations, (101, 102))
        model = CircuitFactorModel(
            small_circuit(), STATE, state_variable='exit', entry_variable='entry',
            initial_probabilities=(0.6, 0.4))
        result = model.evaluate(dataset)
        self.assertEqual(set(result.losses), {7, 12})
        # 整数身份的无解释报错仍携带身份。
        bad = build_model()
        with self.assertRaises(TrajectoryImpossibleError) as ctx2:
            bad.evaluate([{'trajectory_id': 99, 'segment_number': 1,
                          'declared_count': 1, 'entry_state': 'fault',
                          'readings': {'vibration': 'low',
                                       'temperature': 'normal'}}])
        self.assertEqual(ctx2.exception.trajectory_id, 99)
        self.assertIn('99', str(ctx2.exception))


class TestChainDP(unittest.TestCase):
    def test_dp_matches_enumeration_random(self):
        import random
        rng = random.Random(7)
        for trial in range(60):
            n = rng.randint(1, 5)
            s = rng.randint(2, 4)
            log_q = [[[rng.uniform(-4.0, -0.05) for _ in range(s)]
                      for _ in range(s)] for _ in range(n)]
            pi = [rng.random() + 0.05 for _ in range(s)]
            log_pi = [log(p / sum(pi)) for p in pi]
            evidence = [None] * (n + 1)
            for k in range(n + 1):
                if rng.random() < 0.5:
                    evidence[k] = rng.randrange(s)
            result = forward_backward(log_q, log_pi, evidence)
            ref_z = enumerate_trajectory_log_z(log_q, log_pi, evidence, s)
            self.assertIsNotNone(result)
            self.assertAlmostEqual(result.log_z, ref_z, delta=1e-12)
            # 边后验与初始后验归一。
            for edge in result.edge_marginals:
                self.assertAlmostEqual(sum(map(sum, edge)), 1.0, delta=1e-12)
            self.assertAlmostEqual(sum(result.initial_marginals), 1.0, delta=1e-12)

    def test_all_zero_path_returns_none(self):
        log_q = [[[ZERO, ZERO], [ZERO, ZERO]]]
        log_pi = [log(0.5), log(0.5)]
        self.assertIsNone(forward_backward(log_q, log_pi))

    def test_long_chain_is_linear_and_finite(self):
        n, s = 3000, 4
        rng_seed = 11
        from random import Random
        rng = Random(rng_seed)
        log_q = [[[rng.uniform(-2.0, -0.1) for _ in range(s)]
                  for _ in range(s)] for _ in range(n)]
        log_pi = [log(1.0 / s)] * s
        started = time.perf_counter()
        result = forward_backward(log_q, log_pi)
        elapsed = time.perf_counter() - started
        self.assertIsNotNone(result)
        self.assertTrue(result.log_z != ZERO)
        self.assertLess(elapsed, 10.0)
        self.assertEqual(len(result.edge_marginals), n)


class TestCircuitContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.program = small_circuit()
        cls.payload = small_payload()
        cls.model = CircuitFactorModel(
            cls.program, STATE, state_variable='exit', entry_variable='entry',
            initial_probabilities=(0.6, 0.4))
        cls.z0 = cls.model.scheme.initial_vector()
        cls.dataset = assemble_trajectories(cls.payload)

    def test_group_layout_and_structural_zeros_fixed(self):
        # 初始组 2 个正选项；7 个电路表组；x1 表只有 1 个正选项。
        # 坐标总数 = 初始 2 + 五张两态叶各 2（e0/x0/r0/e1/r1）+ x1 的 1
        #          + 两分支混合权重 2 = 15。
        names = [g.name for g in self.model.scheme.groups]
        self.assertEqual(names[0], 'initial_distribution')
        self.assertIn('circuit:leaf:x1', names)
        x1_group = self.model.scheme.groups[names.index('circuit:leaf:x1')]
        self.assertEqual(x1_group.size, 2)
        self.assertEqual(x1_group.positive, (1,))
        self.assertEqual(self.model.scheme.size, 15)
        tables = self.model.scheme.log_prob_tables(self.z0)
        x1_table = tables[names.index('circuit:leaf:x1')]
        self.assertEqual(x1_table[0], ZERO)  # 结构零保持固定
        self.assertAlmostEqual(exp(x1_table[1]), 1.0, places=15)
        for table in tables:
            positive_prob = sum(exp(v) for v in table if v != ZERO)
            self.assertAlmostEqual(positive_prob, 1.0, delta=1e-12)

    def test_per_trajectory_losses_match_centralized_reference(self):
        result = self.model.evaluate(self.dataset, self.z0)
        ref_total, ref_losses = brute_force_reference(self.model, self.payload, self.z0)
        for tid, loss in result.losses.items():
            self.assertLessEqual(abs(loss - ref_losses[tid]), 1e-8,
                                 msg=f'trajectory {tid} loss mismatch')
        self.assertLessEqual(abs(result.sum_nll - ref_total), 1e-8)
        self.assertEqual(set(result.losses), {'A', 'B', 'C'})

    def test_gradients_match_centralized_finite_difference_within_1e_8(self):
        result = self.model.evaluate(self.dataset, self.z0)

        def loss_fn(vector):
            return brute_force_reference(self.model, self.payload, vector)[0]

        fd = finite_difference_gradients(loss_fn, self.z0, epsilon=1e-4, order=4)
        error = max_abs_error(result.sum_gradients, fd)
        self.assertLessEqual(error, 1e-8, msg=f'gradient max abs error {error}')
        self.assertEqual(len(result.gradients), self.model.scheme.size)
        self.assertTrue(all(g == g and abs(g) < 1e12 for g in result.gradients))

    def test_gradients_match_enumeration_reference_fd(self):
        # 另一条独立参考路径：centralized_nll（枚举 + 电路因子）。
        result = self.model.evaluate(self.dataset, self.z0)
        fd = finite_difference_gradients(
            lambda v: centralized_nll(self.model, self.dataset, v)[0],
            self.z0, epsilon=1e-4, order=4)
        self.assertLessEqual(max_abs_error(result.sum_gradients, fd), 1e-8)

    def test_mean_reduction_scales(self):
        total = self.model.evaluate(self.dataset, self.z0, reduction='sum')
        mean = self.model.evaluate(self.dataset, self.z0, reduction='mean')
        self.assertAlmostEqual(mean.nll, total.sum_nll / 3, places=14)
        for g, gm in zip(total.gradients, mean.gradients):
            self.assertAlmostEqual(gm, g / 3, places=14)

    def test_fixed_initial_distribution_path(self):
        model = CircuitFactorModel(
            self.program, STATE, state_variable='exit', entry_variable='entry',
            initial_probabilities=(0.6, 0.4), train_initial=False)
        self.assertEqual(model.scheme.size, 13)  # 仅电路 7 组坐标
        result = model.evaluate(self.dataset)
        fd = finite_difference_gradients(
            lambda v: centralized_nll(model, self.dataset, v)[0],
            model.scheme.initial_vector(), epsilon=1e-4, order=4)
        self.assertLessEqual(max_abs_error(result.sum_gradients, fd), 1e-8)

    def test_no_entry_variable_path(self):
        variables = (Variable('exit', STATE), Variable('reading', READING))
        nodes = {
            'x': Leaf('exit', (0.7, 0.3)),
            'r': Leaf('reading', (0.9, 0.1)),
            'root': Product(('x', 'r')),
        }
        program = compile_circuit(Definition(variables, nodes, 'root'))
        model = CircuitFactorModel(program, STATE, state_variable='exit',
                                   initial_probabilities=(0.5, 0.5))
        self.assertFalse(model.conditional_entry)
        result = model.evaluate(self.dataset)
        fd = finite_difference_gradients(
            lambda v: centralized_nll(model, self.dataset, v)[0],
            model.scheme.initial_vector(), epsilon=1e-4, order=4,
            coordinates=(0, 1, 2))
        for i in (0, 1, 2):
            self.assertLess(abs(result.sum_gradients[i] - fd[i]), 1e-7)

    def test_unknown_evidence_rejected(self):
        bad = [{'trajectory_id': 'X', 'segment_number': 1, 'declared_count': 1,
                'readings': {'unknown_channel': 'x'}}]
        with self.assertRaises(ValueError):
            self.model.evaluate(bad, self.z0)
        bad_state = [{'trajectory_id': 'X', 'segment_number': 1,
                      'declared_count': 1, 'readings': {'reading': 'zzz'}}]
        with self.assertRaises(ValueError):
            self.model.evaluate(bad_state, self.z0)


class TestInvariance(unittest.TestCase):
    def test_station_partition_batch_and_order_invariance(self):
        demo = build_demo_payload()
        station_map = demo['station_map']
        flat = demo['flat_shuffled']
        model = build_model()
        z = model.scheme.initial_vector()

        base = model.evaluate(assemble_trajectories(station_map), z)
        flat_result = model.evaluate(assemble_trajectories(flat), z)
        self.assertEqual(set(base.losses), set(flat_result.losses))
        for tid in base.losses:
            self.assertAlmostEqual(base.losses[tid], flat_result.losses[tid],
                                   delta=1e-12)
        self.assertLessEqual(max_abs_error(base.sum_gradients,
                                           flat_result.sum_gradients), 1e-10)

        # 重新分站：按段号循环分配到不同站。
        repartitioned = {station: [] for station in
                         ('station-alpha', 'station-beta', 'station-gamma')}
        for record in flat:
            moved = dict(record)
            moved['station'] = ('station-alpha', 'station-beta', 'station-gamma')[
                record['segment_number'] % 3]
            repartitioned[moved['station']].append(moved)
        repart_result = model.evaluate(assemble_trajectories(repartitioned), z)
        for tid in base.losses:
            self.assertAlmostEqual(base.losses[tid], repart_result.losses[tid],
                                   delta=1e-12)
        self.assertLessEqual(max_abs_error(base.sum_gradients,
                                           repart_result.sum_gradients), 1e-10)

        # 分批累积（batch_size=1/2/3）与全批一致。
        dataset = assemble_trajectories(station_map)
        for batch_size in (1, 2, 3):
            batched = accumulate_batches(model, dataset, batch_size=batch_size,
                                         logits=z)
            for tid in base.losses:
                self.assertAlmostEqual(base.losses[tid], batched.losses[tid],
                                       delta=1e-12)
            self.assertLessEqual(max_abs_error(base.sum_gradients,
                                               batched.gradients), 1e-10)

    def test_repeated_evaluation_deterministic(self):
        model = build_model()
        dataset = assemble_trajectories(build_demo_payload()['station_map'])
        first = model.evaluate(dataset)
        second = model.evaluate(dataset)
        self.assertEqual(first.losses, second.losses)
        self.assertEqual(first.gradients, second.gradients)


class TestImpossibleTrajectory(unittest.TestCase):
    def test_legal_but_impossible_names_trajectory(self):
        model = build_model()  # 初始分布中 fault(坐标2) 为结构零
        payload = [{
            'trajectory_id': 'T-NO-EXPLANATION',
            'segment_number': 1, 'declared_count': 1,
            'entry_state': 'fault',
            'readings': {'vibration': 'low', 'temperature': 'normal'},
        }]
        with self.assertRaises(TrajectoryImpossibleError) as ctx:
            model.evaluate(payload)
        self.assertEqual(ctx.exception.trajectory_id, 'T-NO-EXPLANATION')
        self.assertIn('T-NO-EXPLANATION', str(ctx.exception))


class TestLongTrajectory(unittest.TestCase):
    def test_long_trajectory_computable_and_consistent(self):
        model = build_model()
        z = model.scheme.initial_vector()
        n = 1200
        records = []
        rng_state = 12345
        from random import Random
        rng = Random(rng_state)
        stations = ('station-alpha', 'station-beta', 'station-gamma')
        for position in range(1, n + 1):
            records.append({
                'trajectory_id': 'T-LONG', 'segment_number': position,
                'declared_count': n, 'station': stations[position % 3],
                'readings': {'vibration': rng.choice(('low', 'high')),
                             'temperature': rng.choice(('normal', 'warm', 'hot'))},
            })
        started = time.perf_counter()
        result = model.evaluate(records, z)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 15.0)
        self.assertTrue(result.nll > 0 and result.nll != float('inf'))
        self.assertTrue(all(g == g and abs(g) < 1e12 for g in result.gradients))

        # 到达顺序打乱不影响长轨迹结果。
        shuffled = list(reversed(records))
        result_shuffled = model.evaluate(shuffled, z)
        self.assertAlmostEqual(result.losses['T-LONG'],
                               result_shuffled.losses['T-LONG'], delta=1e-12)
        self.assertEqual(result.gradients, result_shuffled.gradients)

        # 抽查若干 Logit 坐标对 DP 损失的有限差梯度。
        coords = (0, model.scheme.size // 2, model.scheme.size - 1)

        def dp_loss(vector):
            return model.evaluate(records, tuple(vector)).sum_nll

        fd = finite_difference_gradients(dp_loss, z, epsilon=1e-4, order=4,
                                         coordinates=coords)
        for i in coords:
            self.assertLess(abs(result.sum_gradients[i] - fd[i]), 1e-6)


class TestTraining(unittest.TestCase):
    def test_gradient_descent_reduces_nll(self):
        program = small_circuit()
        payload = small_payload()
        model = CircuitFactorModel(
            program, STATE, state_variable='exit', entry_variable='entry',
            initial_probabilities=(0.6, 0.4))
        z0 = model.scheme.initial_vector()
        nll0 = model.evaluate(payload, z0).nll
        trainer = TrajectoryTrainer(model, learning_rate=0.05)
        report = trainer.fit(payload, steps=40)
        self.assertLess(report.evaluation.nll, nll0 - 0.5)
        self.assertLess(report.history[-1], report.history[0])

    def test_train_joint_facade_and_batch(self):
        report = train_joint_trajectories(
            small_circuit(), small_payload(), STATE,
            state_variable='exit', entry_variable='entry',
            initial_probabilities=(0.6, 0.4), steps=5, learning_rate=0.1,
            batch_size=2)
        self.assertEqual(len(report.history), 6)  # 每步一条 + 最终一条
        self.assertTrue(report.evaluation.nll > 0)


class TestCliSelfCheck(unittest.TestCase):
    def test_self_check_report_passes_contract(self):
        report = run_self_check(long_segments=40)
        self.assertTrue(report['ok'], msg=report)
        for name, value in report['checks'].items():
            self.assertLessEqual(value, report['thresholds'][name],
                                 msg=f'{name}={value}')
        self.assertEqual(report['error_cases']['duplicate']['type'],
                         'DuplicateSegmentError')
        self.assertEqual(report['error_cases']['missing']['type'],
                         'MissingSegmentError')
        self.assertEqual(report['error_cases']['impossible']['type'],
                         'TrajectoryImpossibleError')
        self.assertTrue(report['training']['decreased'])

    def test_cli_workflow_subprocess(self):
        import subprocess
        proc = subprocess.run(
            [sys.executable, '-B', '-m', 'posteriorfoundry', 'trajectory'],
            cwd=WORKSPACE, capture_output=True, text=True, timeout=180)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        import json
        line = proc.stdout.strip().splitlines()[-1]
        obj = json.loads(line)
        self.assertEqual(obj['workflow'], 'trajectory')
        self.assertTrue(obj['result']['ok'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
