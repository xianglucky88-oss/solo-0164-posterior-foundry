"""随机模糊测试：随机生成小问题并与独立暴力参考逐值精确比对。"""
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TEST_DIR))
sys.path.insert(0, str(TEST_DIR.parent))

from reinspection import (Attribute, Condition, Factor, Reading, Sample, Test,
                          LeafNode, Scheme, TestNode)
from reinspection.inference import InspectionEngine
from reinspection.model import Classifier

from brute_force import brute_force


def random_problem(rng):
    states_a = tuple('a0 a1'.split())
    states_b = tuple('b0 b1 b2'.split())
    p = rng.randint(1, 9)
    sample = Sample(
        's',
        (Attribute('a', states_a), Attribute('b', states_b)),
        (Factor(('a',), [(('a0',), Fraction(p, 10)), (('a1',), Fraction(10 - p, 10))]),
         Factor(('b',), [((state,), Fraction(w, 6)) for state, w in
                         zip(states_b, (1, 2, 3))])),
        (),
    )
    # 读数对 (a,b) 做随机但保证互斥穷尽的划分。
    cells = [(a, b) for a in states_a for b in states_b]
    rng.shuffle(cells)
    cut = rng.randint(1, len(cells) - 1)
    groups = (cells[:cut], cells[cut:])
    readings = []
    for name, group in zip(('r_lo', 'r_hi'), groups):
        readings.append(Reading(name, tuple(
            Condition({'a': a, 'b': b}) for a, b in group)))
    test_a = Test('t', rng.randint(1, 5), tuple(readings))

    # 第二个测试只读 a（局部作用域）。
    test_b = Test('u', rng.randint(1, 5), (
        Reading('a0r', (Condition({'a': 'a0'}),)),
        Reading('a1r', (Condition({'a': 'a1'}),)),
    ))
    costs = {x: {y: (0 if x == y else rng.randint(1, 9)) for y in states_a}
             for x in states_a}
    classifier = Classifier('a', states_a, None, costs)

    # 随机两层 DAG：n0 -> n1/leaf，n1 -> leaf。
    leaf = LeafNode('leaf')
    nodes = {
        'n0': TestNode('n0', 's', 't', {'r_lo': 'n1', 'r_hi': 'leaf'}),
        'n1': TestNode('n1', 's', 'u',
                       {'a0r': 'leaf', 'a1r': 'leaf'}),
        'leaf': leaf,
    }
    scheme = Scheme(nodes, 'n0')
    engine = InspectionEngine((('s', sample),),
                              (('t', test_a), ('u', test_b)),
                              (('s', classifier),), scheme,
                              budget=rng.choice([0, 2, 6, 10, None]))
    return engine


class FuzzTests(unittest.TestCase):
    def test_random_problems_match_brute_force(self):
        rng = random.Random(20261209)
        for _ in range(200):
            engine = random_problem(rng)
            outcome = engine.run()
            pmf, loss, p_leaf, p_cutoff = brute_force(engine)
            self.assertEqual(dict(outcome.spend_pmf), pmf)
            self.assertEqual(outcome.expected_loss, loss)
            self.assertEqual(outcome.p_leaf, p_leaf)
            self.assertEqual(outcome.p_cutoff, p_cutoff)
            self.assertEqual(outcome.p_leaf + outcome.p_cutoff, Fraction(1))
            self.assertEqual(sum(outcome.spend_pmf.values(), Fraction(0)), Fraction(1))
            for probability in outcome.spend_pmf.values():
                self.assertTrue(0 <= probability <= 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
