"""共享节点 DAG、深混合层级与 1e-8 严格容差校验。"""
import sys
import math

sys.path.insert(0, '/workspace')
sys.path.insert(0, '/workspace/verification')

from posteriorfoundry import Variable, Leaf, Product, Mixture, Definition, compile_circuit
from posteriorfoundry.intake import (IntakeRule, QCCenter, SampleRecord,
                                     score_center, score_batch, BatchDeclaration)
from posteriorfoundry.logmath import ZERO
from reference import reference_center, reference_gradient


TOL = 1e-8


def close(a, b):
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= TOL * max(1.0, abs(a), abs(b))


def shared_dag():
    """共享叶 tone/surface 被多条乘积路径复用，混合下还有二级混合。"""
    variables = (Variable('tone', ('bright', 'dull')),
                 Variable('surface', ('smooth', 'rough')),
                 Variable('shape', ('round', 'long')))
    nodes = {
        'tone': Leaf('tone', (0.7, 0.3)),
        'smooth': Leaf('surface', (0.8, 0.2)),
        'rough': Leaf('surface', (0.25, 0.75)),
        'shape': Leaf('shape', (0.4, 0.6)),
        'path_a': Product(('tone', 'smooth', 'shape')),
        'path_b': Product(('tone', 'rough', 'shape')),
        'path_c': Product(('tone', 'smooth', 'shape')),
        'inner': Mixture(('path_a', 'path_b'), (0.5, 0.5)),
        'outer': Mixture(('path_b', 'path_c'), (0.4, 0.6)),
        'root': Mixture(('inner', 'outer'), (0.65, 0.35)),
    }
    return compile_circuit(Definition(variables, nodes, 'root'))


def test_shared_dag_vs_enumeration():
    print('== 共享 DAG 枚举参考（严格 1e-8） ==')
    program = shared_dag()
    samples = (
        SampleRecord('a', {'tone': 'bright'}),
        SampleRecord('b', {'surface': 'rough'}),
        SampleRecord('c', {'shape': 'round', 'tone': 'dull'}),
        SampleRecord('d', {}),
    )
    centers = (
        QCCenter('c1', 'v1', (IntakeRule('tone', frozenset({'bright'})),), 1),
        QCCenter('c2', 'v2', (
            IntakeRule('tone', frozenset({'bright'})),
            IntakeRule('surface', frozenset({'smooth'})),
            IntakeRule('shape', frozenset({'round'})),
        ), 2),
        QCCenter('none', 'v3', ()),
    )
    for center in centers:
        result = score_center(program, center, samples, gradient_node='inner')
        reference, pass_mass = reference_center(program, center, samples)
        assert result.estimable == (pass_mass > 0.0 or not center.has_filter)
        for scored, ref in zip(result.samples, reference):
            if ref[1] is None:
                continue
            assert close(scored.pass_probability, ref[1]), (
                center.center_id, scored.sample_id, scored.pass_probability, ref[1])
            assert close(scored.log_conditional, ref[2]), (
                center.center_id, scored.sample_id, scored.log_conditional, ref[2])
        if all(r[2] != ZERO for r in reference):
            ref_loss = -sum(r[2] for r in reference) / len(samples)
            assert close(result.batch_loss, ref_loss)
        print(f'  ok: 中心 {center.center_id} 逐样品与批损失在 1e-8 内')


def test_shared_dag_gradient_inner_and_root():
    print('== 共享 DAG 梯度（内层与根混合节点） ==')
    program = shared_dag()
    center = QCCenter('c2', 'v2', (
        IntakeRule('tone', frozenset({'bright'})),
        IntakeRule('surface', frozenset({'smooth'})),
        IntakeRule('shape', frozenset({'round'})),
    ), 2)
    samples = (SampleRecord('a', {'tone': 'bright'}),
               SampleRecord('b', {}),
               SampleRecord('c', {'shape': 'round'}))
    for node in ('inner', 'outer'):
        result = score_center(program, center, samples, gradient_node=node)
        _, pos, fd = reference_gradient(program, center, samples, node)
        analytic = result.gradient[node]['logit_gradient']
        for a, b in zip(analytic, fd):
            assert abs(a - b) <= 1e-6, (node, a, b)
        print(f'  ok: 节点 {node} 梯度与有限差分一致 {tuple(round(x, 6) for x in analytic)}')


def test_reorder_exact_tolerance():
    print('== 重排/拆批严格 1e-8 ==')
    program = shared_dag()
    center = QCCenter('c2', 'v2', (
        IntakeRule('tone', frozenset({'bright'})),
        IntakeRule('surface', frozenset({'smooth'})),
        IntakeRule('shape', frozenset({'round'})),
    ), 2)
    samples = tuple(SampleRecord(f's{i}', {'tone': 'bright'}) for i in range(10))
    full = score_center(program, center, samples, gradient_node='root')
    order = [9, 0, 5, 2, 7, 1, 8, 3, 6, 4]
    reordered = score_center(program, center, tuple(samples[i] for i in order),
                             gradient_node='root')
    by_id = {s.sample_id: s for s in reordered.samples}
    for scored in full.samples:
        other = by_id[scored.sample_id]
        assert abs(scored.pass_probability - other.pass_probability) <= TOL
        assert abs(scored.log_conditional - other.log_conditional) <= TOL
    assert abs(full.batch_loss - reordered.batch_loss) <= TOL
    for a, b in zip(full.gradient['root']['logit_gradient'],
                    reordered.gradient['root']['logit_gradient']):
        assert abs(a - b) <= TOL
    print('  ok: 重排逐样品、批损失、梯度均在 1e-8 内')

    # 拆成三批再等权合并。
    chunks = [samples[0:3], samples[3:7], samples[7:10]]
    parts = [score_center(program, center, chunk, gradient_node='root')
             for chunk in chunks]
    merged_loss = sum(p.batch_loss * len(c) for p, c in zip(parts, chunks)) / len(samples)
    assert abs(full.batch_loss - merged_loss) <= TOL
    merged_grad = [0.0, 0.0]
    for p, chunk in zip(parts, chunks):
        for i, v in enumerate(p.gradient['root']['logit_gradient']):
            merged_grad[i] += v * len(chunk) / len(samples)
    for a, b in zip(full.gradient['root']['logit_gradient'], merged_grad):
        assert abs(a - b) <= TOL
    print('  ok: 拆批合并损失与梯度在 1e-8 内')


def test_batch_declaration_versions_required():
    print('== 版本齐备才发布 ==')
    program = shared_dag()
    center = QCCenter('c', 'v1', (IntakeRule('tone', frozenset({'bright'})),), 1)
    declaration = BatchDeclaration('B', (SampleRecord('s', {}),), (center,))
    report = score_batch(program, declaration)
    assert report.releasable and report.estimable
    try:
        # 手工构造缺版本的中心应被规则层拒绝。
        QCCenter('c', '', (IntakeRule('tone', frozenset({'bright'})),), 1)
        raise AssertionError('缺版本应被拒绝')
    except ValueError:
        print('  ok: 缺规则版本被拒绝')
    # 重复样品身份被拒绝。
    try:
        BatchDeclaration('B', (SampleRecord('s', {}), SampleRecord('s', {})), (center,))
        raise AssertionError('重复样品身份应被拒绝')
    except ValueError:
        print('  ok: 重复样品身份被拒绝')


if __name__ == '__main__':
    test_shared_dag_vs_enumeration()
    test_shared_dag_gradient_inner_and_root()
    test_reorder_exact_tolerance()
    test_batch_declaration_versions_required()
    print('\n共享 DAG 严格校验全部通过。')
