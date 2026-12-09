"""离线示例：两站两件样品的自适应复检方案核算。

样品 alpha 有三个属性，测试只约束其中两个，演示局部条件；样品 beta
与 alpha 独立。方案在共同预算下可能截停，也可能正常到达叶节点。
"""
from fractions import Fraction

from .domain import Attribute, Condition, Reading, Test
from .factor import Factor
from .inference import InspectionEngine
from .io_json import serialize
from .model import Classifier, Sample
from .scheme import LeafNode, Scheme, TestNode


def _build_samples():
    alpha = Sample(
        'alpha',
        (Attribute('tone', ('bright', 'dull')),
         Attribute('surface', ('smooth', 'rough')),
         Attribute('shape', ('round', 'long'))),
        (Factor(('tone',), [(('bright',), Fraction(6, 10)), (('dull',), Fraction(4, 10))]),
         Factor(('surface',), [(('smooth',), Fraction(7, 10)), (('rough',), Fraction(3, 10))]),
         Factor(('shape',), [(('round',), Fraction(5, 10)), (('long',), Fraction(5, 10))])),
        (Condition({'tone': 'bright'}),),
    )
    beta = Sample(
        'beta',
        (Attribute('grade', ('ok', 'bad')),
         Attribute('mark', ('present', 'absent'))),
        (Factor(('grade',), [(('ok',), Fraction(8, 10)), (('bad',), Fraction(2, 10))]),
         Factor(('mark', 'grade'), [
             (('present', 'ok'), Fraction(3, 10)),
             (('present', 'bad'), Fraction(9, 10)),
             (('absent', 'ok'), Fraction(7, 10)),
             (('absent', 'bad'), Fraction(1, 10)),
         ])),
        (),
    )
    return alpha, beta


def _build_tests():
    visual = Test('visual', 5, (
        Reading('clean', (Condition({'tone': 'bright', 'surface': 'smooth'}),)),
        Reading('suspicious', (
            Condition({'tone': 'dull'}),
            Condition({'surface': 'rough'}),
        )),
    ))
    gauge = Test('gauge', 7, (
        Reading('roundish', (Condition({'shape': 'round'}),)),
        Reading('longish', (Condition({'shape': 'long'}),)),
    ))
    mark_test = Test('mark_test', 3, (
        Reading('seen', (Condition({'mark': 'present'}),)),
        Reading('missed', (Condition({'mark': 'absent'}),)),
    ))
    return visual, gauge, mark_test


def _build_classifiers(alpha, beta):
    alpha_costs = {
        'round': {'round': 0, 'long': 4},
        'long': {'round': 6, 'long': 0},
    }
    beta_costs = {
        'ok': {'ok': 0, 'bad': 9},
        'bad': {'ok': 5, 'bad': 0},
    }
    return (
        Classifier('shape', ('round', 'long'), None, alpha_costs),
        Classifier('grade', ('ok', 'bad'), None, beta_costs),
    )


def _build_scheme():
    nodes = {
        'start': TestNode('start', 'alpha', 'visual',
                          {'clean': 'measure', 'suspicious': 'leaf_a'}),
        'measure': TestNode('measure', 'alpha', 'gauge',
                            {'roundish': 'mark', 'longish': 'mark'}),
        'mark': TestNode('mark', 'beta', 'mark_test',
                         {'seen': 'leaf_b', 'missed': 'leaf_b'}),
        'leaf_a': LeafNode('leaf_a'),
        'leaf_b': LeafNode('leaf_b'),
    }
    return Scheme(nodes, 'start')


def example_problem(budget=20):
    alpha, beta = _build_samples()
    visual, gauge, mark_test = _build_tests()
    classifiers = _build_classifiers(alpha, beta)
    scheme = _build_scheme()
    return InspectionEngine(
        (('alpha', alpha), ('beta', beta)),
        (('visual', visual), ('gauge', gauge), ('mark_test', mark_test)),
        (('alpha', classifiers[0]), ('beta', classifiers[1])),
        scheme, budget)


def main():
    import json
    for budget in (20, 11, 4):
        outcome = example_problem(budget).run()
        print(json.dumps({'budget': budget, 'result': serialize(outcome)},
                         ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
