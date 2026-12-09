"""端到端校验：枚举参考、梯度有限差分、拆批/重排一致性。"""
import sys
import math

sys.path.insert(0, '/workspace')
sys.path.insert(0, '/workspace/verification')

from posteriorfoundry import Variable, Leaf, Product, Mixture, Definition, compile_circuit
from posteriorfoundry.intake import (IntakeRule, QCCenter, SampleRecord,
                                     BatchDeclaration, score_center, score_batch)
from posteriorfoundry.logmath import ZERO
from reference import reference_center, reference_gradient


def build_circuit():
    variables = (Variable('tone', ('bright', 'dull')),
                 Variable('surface', ('smooth', 'rough')),
                 Variable('shape', ('round', 'long')))
    nodes = {
        'bright': Leaf('tone', (0.85, 0.15)),
        'dull': Leaf('tone', (0.25, 0.75)),
        'smooth': Leaf('surface', (0.9, 0.1)),
        'rough': Leaf('surface', (0.2, 0.8)),
        'shape': Leaf('shape', (0.3, 0.7)),
        'high': Product(('bright', 'smooth', 'shape')),
        'low': Product(('dull', 'rough', 'shape')),
        'root': Mixture(('high', 'low'), (0.6, 0.4)),
    }
    return compile_circuit(Definition(variables, nodes, 'root'))


def build_circuit_with_zero_weight():
    variables = (Variable('tone', ('bright', 'dull')),
                 Variable('surface', ('smooth', 'rough')),
                 Variable('shape', ('round', 'long')))
    nodes = {
        'bright': Leaf('tone', (0.85, 0.15)),
        'dull': Leaf('tone', (0.25, 0.75)),
        'smooth': Leaf('surface', (0.9, 0.1)),
        'rough': Leaf('surface', (0.2, 0.8)),
        'shape': Leaf('shape', (0.3, 0.7)),
        'high': Product(('bright', 'smooth', 'shape')),
        'low': Product(('dull', 'rough', 'shape')),
        # 结构零：low 分支权重为 0，固定不参与 Logit。
        'root': Mixture(('high', 'low'), (1.0, 0.0)),
    }
    return compile_circuit(Definition(variables, nodes, 'root'))


def close(a, b, tol=1e-8):
    if a is None or b is None:
        return a == b
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print(f'  ok: {message}')


def test_against_enumeration():
    print('== 枚举参考一致性 ==')
    program = build_circuit()
    samples = (
        SampleRecord('s1', {'tone': 'bright'}),
        SampleRecord('s2', {'tone': 'dull', 'surface': 'rough'}),
        SampleRecord('s3', {'shape': 'round'}),
        SampleRecord('s4', {'tone': 'bright', 'surface': 'smooth'}),
        SampleRecord('s5', {'surface': 'smooth'}),
        SampleRecord('s6', {}),
    )
    centers = (
        QCCenter('none', 'v1', ()),
        QCCenter('strict', 'v2', (
            IntakeRule('tone', frozenset({'bright'})),
            IntakeRule('surface', frozenset({'smooth'})),
        ), required_matches=2),
        QCCenter('any-one', 'v3', (
            IntakeRule('tone', frozenset({'bright'})),
            IntakeRule('surface', frozenset({'smooth'})),
            IntakeRule('shape', frozenset({'round'})),
        ), required_matches=1),
        QCCenter('two-of-three', 'v4', (
            IntakeRule('tone', frozenset({'bright'})),
            IntakeRule('surface', frozenset({'smooth'})),
            IntakeRule('shape', frozenset({'round'})),
        ), required_matches=2),
    )
    for center in centers:
        print(f' center {center.center_id}')
        result = score_center(program, center, samples)
        reference, pass_mass = reference_center(program, center, samples)
        if not center.has_filter:
            check(result.estimable, '无筛选中心可估计')
        elif pass_mass == 0.0:
            check(not result.estimable, '无支持中心标记不可估计')
            continue
        else:
            check(result.estimable, '有支持中心可估计')
        for scored, ref in zip(result.samples, reference):
            _, ref_pass, ref_log, _, _, _ = ref
            check(scored.sample_id == ref[0], '样品身份保持')
            if ref_pass is None:
                check(not result.estimable, '参考标记不可估计一致')
                continue
            check(close(scored.pass_probability, ref_pass),
                  f'{scored.sample_id} 通过概率 {scored.pass_probability:.10f} vs {ref_pass:.10f}')
            check(close(scored.log_conditional, ref_log),
                  f'{scored.sample_id} 条件对数概率 {scored.log_conditional:.10f} vs {ref_log:.10f}')
        if any(r[2] == ZERO for r in reference):
            ref_loss = math.inf
        else:
            ref_loss = -sum(r[2] for r in reference) / len(samples)
        check(close(result.batch_loss, ref_loss),
              f'整批损失 {result.batch_loss:.10f} vs {ref_loss:.10f}')


def test_incompatible_record():
    print('== 不相容记录 -> 负无穷 / 正无穷 ==')
    program = build_circuit()
    # 要求 tone=bright 且 surface=smooth；记录直接违反。
    center = QCCenter('strict', 'v2', (
        IntakeRule('tone', frozenset({'bright'})),
        IntakeRule('surface', frozenset({'smooth'})),
    ), required_matches=2)
    samples = (SampleRecord('bad', {'tone': 'dull', 'surface': 'rough'}),
               SampleRecord('good', {'tone': 'bright', 'surface': 'smooth'}))
    result = score_center(program, center, samples)
    check(result.estimable, '规则本身有支持')
    check(result.samples[0].log_conditional == ZERO, '不相容记录条件对数概率为负无穷')
    check(result.samples[0].pass_probability == 0.0, '不相容记录通过概率为 0')
    check(result.batch_loss == math.inf, '含负无穷记录时批损失为正无穷')
    check(result.gradient is None, '无穷损失无梯度')


def build_circuit_with_zero_state():
    """tone 只取 bright：dull 状态为结构零，规则要求 dull 必然无支持。"""
    variables = (Variable('tone', ('bright', 'dull')),
                 Variable('surface', ('smooth', 'rough')))
    nodes = {
        'bright': Leaf('tone', (1.0, 0.0)),
        'smooth': Leaf('surface', (0.6, 0.4)),
        'combo': Product(('bright', 'smooth')),
        'root': Mixture(('combo',), (1.0,)),
    }
    return compile_circuit(Definition(variables, nodes, 'root'))


def test_unsupported_rule():
    print('== 规则无支持 -> 中心不可估计 ==')
    program = build_circuit()
    # 重复属性规则在构造期即被拒绝。
    try:
        QCCenter('impossible', 'v9', (
            IntakeRule('tone', frozenset({'bright'})),
            IntakeRule('tone', frozenset({'dull'})),
        ), required_matches=2)
        raise AssertionError('重复属性规则应被拒绝')
    except ValueError:
        print('  ok: 重复属性规则被拒绝')
    # 结构零电路：dull 状态概率恒为零，要求 dull 命中的规则在模型下无支持。
    zero_program = build_circuit_with_zero_state()
    center = QCCenter('dead-rule', 'v9', (
        IntakeRule('tone', frozenset({'dull'})),
    ), required_matches=1)
    samples = (SampleRecord('s1', {'surface': 'smooth'}),
               SampleRecord('s2', {}))
    result = score_center(zero_program, center, samples)
    check(not result.estimable, '规则事件无支持时不可估计')
    check(result.batch_loss == math.inf, '不可估计中心批损失为正无穷')
    check(result.gradient is None, '不可估计中心无梯度')
    check(all(sample.pass_probability == 0.0 for sample in result.samples),
          '不可估计中心逐样品通过概率为零')
    # 同一电路上的可满足规则仍然可估计，其他中心结果保留。
    alive = QCCenter('alive', 'v1', (
        IntakeRule('tone', frozenset({'bright'})),
    ), required_matches=1)
    alive_result = score_center(zero_program, alive, samples)
    check(alive_result.estimable, '可满足规则照常可估计')


def test_partial_observations_retained():
    print('== 未记录筛选属性保留全部解释 ==')
    program = build_circuit()
    center = QCCenter('tone-only', 'v1', (
        IntakeRule('tone', frozenset({'bright'})),
    ), required_matches=1)
    # 只记录 surface，未记录 tone：通过概率应等于模型先验 P(tone=bright)。
    sample = SampleRecord('partial', {'surface': 'smooth'})
    result = score_center(program, center, (sample,))
    ref, _ = reference_center(program, center, (sample,))
    check(close(result.samples[0].pass_probability, ref[0][1]),
          f'部分观测通过概率 {result.samples[0].pass_probability:.10f}')
    check(close(result.samples[0].log_conditional, ref[0][2]),
          '部分观测条件对数概率与枚举一致')


def test_gradient_finite_difference():
    print('== Logit 梯度有限差分（含结构零） ==')
    program = build_circuit_with_zero_weight()
    center = QCCenter('any-one', 'v3', (
        IntakeRule('tone', frozenset({'bright'})),
        IntakeRule('surface', frozenset({'smooth'})),
    ), required_matches=1)
    samples = (
        SampleRecord('s1', {'tone': 'bright'}),
        SampleRecord('s2', {'shape': 'round'}),
        SampleRecord('s3', {}),
    )
    result = score_center(program, center, samples, gradient_node='root')
    check(result.gradient is not None, '有限损失交付梯度')
    entry = result.gradient['root']
    check(entry['positive_branches'] == (0,), '结构零分支被排除')
    base_loss, positive, fd = reference_gradient(program, center, samples, 'root')
    check(close(result.batch_loss, base_loss), '梯度基线下损失一致')
    for local, (analytic, numeric) in enumerate(
            zip(entry['logit_gradient'], fd)):
        check(close(analytic, numeric, tol=1e-6),
              f'Logit[{positive[local]}] 解析梯度 {analytic:.8f} vs 差分 {numeric:.8f}')

    # 多正权重节点的梯度。
    program2 = build_circuit()
    result2 = score_center(program2, center, samples, gradient_node='root')
    base_loss2, positive2, fd2 = reference_gradient(program2, center, samples, 'root')
    entry2 = result2.gradient['root']
    check(entry2['positive_branches'] == (0, 1), '两个正权重选项都参与')
    for local, (analytic, numeric) in enumerate(
            zip(entry2['logit_gradient'], fd2)):
        check(close(analytic, numeric, tol=1e-6),
              f'多权重 Logit[{positive2[local]}] {analytic:.8f} vs {numeric:.8f}')

    # 无筛选中心走标量反向流路径，梯度同样对有限差分成立。
    plain = QCCenter('plain', 'v1', ())
    plain_result = score_center(program2, plain, samples, gradient_node='root')
    _, plain_pos, plain_fd = reference_gradient(program2, plain, samples, 'root')
    for analytic, numeric in zip(
            plain_result.gradient['root']['logit_gradient'], plain_fd):
        check(close(analytic, numeric, tol=1e-6),
              f'无筛选 Logit 梯度 {analytic:.8f} vs {numeric:.8f}')


def test_split_reorder_invariance():
    print('== 拆批/重排一致性 ==')
    program = build_circuit()
    center = QCCenter('two-of-three', 'v4', (
        IntakeRule('tone', frozenset({'bright'})),
        IntakeRule('surface', frozenset({'smooth'})),
        IntakeRule('shape', frozenset({'round'})),
    ), required_matches=2)
    samples = tuple(SampleRecord(f's{i}', {'tone': 'bright'}) for i in range(8))
    full = score_center(program, center, samples, gradient_node='root')

    shuffled = list(samples)
    shuffled.reverse()
    reordered = score_center(program, center, tuple(shuffled), gradient_node='root')
    by_id = {s.sample_id: s for s in reordered.samples}
    for scored in full.samples:
        check(close(scored.pass_probability, by_id[scored.sample_id].pass_probability),
              '重排后逐样品通过概率一致')
        check(close(scored.log_conditional, by_id[scored.sample_id].log_conditional),
              '重排后逐样品条件分数一致')
    check(close(full.batch_loss, reordered.batch_loss), '重排后整批损失一致')
    g_full = full.gradient['root']['logit_gradient']
    g_re = reordered.gradient['root']['logit_gradient']
    for a, b in zip(g_full, g_re):
        check(close(a, b), '重排后梯度一致')

    halves = [samples[:4], samples[4:]]
    split_losses = [score_center(program, center, half, gradient_node='root')
                    for half in halves]
    combined_loss = sum(r.batch_loss * len(half) for r, half in
                        zip(split_losses, halves)) / len(samples)
    check(close(full.batch_loss, combined_loss),
          f'拆批合并损失 {full.batch_loss:.10f} vs {combined_loss:.10f}')
    combined_grad = [0.0] * len(g_full)
    for r, half in zip(split_losses, halves):
        for i, value in enumerate(r.gradient['root']['logit_gradient']):
            combined_grad[i] += value * len(half) / len(samples)
    for a, b in zip(g_full, combined_grad):
        check(close(a, b), '拆批合并梯度一致')


def test_batch_report_and_gate():
    print('== 整批报告与发布闸门 ==')
    zero_program = build_circuit_with_zero_state()
    good_center = QCCenter('good', 'v1', (
        IntakeRule('tone', frozenset({'bright'})),
    ), required_matches=1)
    # dull 是结构零状态，要求 dull 命中的规则在模型下无支持。
    bad_center = QCCenter('bad', 'v9', (
        IntakeRule('tone', frozenset({'dull'})),
    ), required_matches=1)
    declaration = BatchDeclaration('B1', (
        SampleRecord('s1', {'tone': 'bright'}),
        SampleRecord('s2', {'surface': 'smooth'}),
    ), (good_center, bad_center), gradient_node='root')
    report = score_batch(zero_program, declaration)
    check(not report.estimable, '纳入不可估计中心时整批标记不可估计')
    check(report.mean_loss == math.inf, '不可估计时整批均值为正无穷')
    good_result = next(c for c in report.centers if c.center_id == 'good')
    check(good_result.estimable and math.isfinite(good_result.batch_loss),
          '其他中心结果保留且有限')
    check(good_result.gradient is not None, '有限中心仍交付梯度')

    try:
        BatchDeclaration('', (SampleRecord('s1', {}),), (good_center,))
        raise AssertionError('空批 id 应被拒绝')
    except ValueError:
        print('  ok: 空批 id 被拒绝')
    try:
        BatchDeclaration('B', (), (good_center,))
        raise AssertionError('空样品应被拒绝')
    except ValueError:
        print('  ok: 空样品被拒绝')


def test_no_filter_center_matches_likelihood():
    print('== 无筛选中心等价普通似然 ==')
    from posteriorfoundry import log_likelihood
    program = build_circuit()
    center = QCCenter('plain', 'v1', ())
    samples = (SampleRecord('s1', {'tone': 'bright'}),
               SampleRecord('s2', {'shape': 'long'}))
    result = score_center(program, center, samples, gradient_node='root')
    for sample, scored in zip(samples, result.samples):
        ll = log_likelihood(program, dict(sample.observed))
        check(close(scored.log_conditional, ll), '无筛选条件分数等于对数似然')
        check(scored.pass_probability == 1.0, '无筛选通过概率恒为 1')


if __name__ == '__main__':
    test_against_enumeration()
    test_incompatible_record()
    test_unsupported_rule()
    test_partial_observations_retained()
    test_gradient_finite_difference()
    test_split_reorder_invariance()
    test_batch_report_and_gate()
    test_no_filter_center_matches_likelihood()
    print('\n全部校验通过。')
