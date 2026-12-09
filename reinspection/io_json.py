"""把调用方的 JSON 声明装载成可核算的对象，并把结果序列化回 JSON。

所有数值在内部使用精确有理数；输出层同时给出精确分数字符串与
1e-12 精度的小数值，便于与独立参考实现逐档比对。
"""
import json
from fractions import Fraction

from .domain import Attribute, Reading, Test, parse_condition
from .errors import SpecificationError
from .factor import Factor, as_weight
from .inference import InspectionEngine
from .model import Sample, build_classifier
from .scheme import LeafNode, Scheme, TestNode


def _parse_factor(payload, location):
    if not isinstance(payload, dict):
        raise SpecificationError('先验因子必须是对象', location)
    scope = payload.get('scope')
    table = payload.get('table')
    if not isinstance(scope, list) or not scope or any(not isinstance(x, str) for x in scope):
        raise SpecificationError('因子 scope 必须是非空字符串数组', location)
    if not isinstance(table, dict) or not table:
        raise SpecificationError('因子 table 必须是非空对象', location)
    rows = []
    for raw_key, raw_weight in table.items():
        if isinstance(raw_key, str):
            key = tuple(part.strip() for part in raw_key.split('|'))
        elif isinstance(raw_key, list):
            key = tuple(raw_key)
        else:
            raise SpecificationError(f'因子行键 {raw_key!r} 必须是数组或 | 分隔字符串',
                                     location)
        if len(key) != len(scope):
            raise SpecificationError(
                f'因子行 {raw_key!r} 的取值数与作用域 {scope} 不一致', location)
        try:
            weight = as_weight(raw_weight)
        except ValueError as exc:
            raise SpecificationError(str(exc), location) from None
        rows.append((key, weight))
    return Factor(tuple(scope), rows)


def load_problem(payload):
    """解析完整问题声明并返回可直接运行的核算器。"""
    if not isinstance(payload, dict):
        raise SpecificationError('问题声明必须是 JSON 对象')
    budget = payload.get('budget')
    if budget is not None and (not isinstance(budget, int) or isinstance(budget, bool)
                               or budget < 0):
        raise SpecificationError('共同预算必须是非负整数或 null')

    samples = {}
    sample_payloads = payload.get('samples', [])
    if not isinstance(sample_payloads, list) or not sample_payloads:
        raise SpecificationError('samples 必须是非空数组')
    for item in sample_payloads:
        location = {'sample': item.get('sample_id')}
        sample_id = item.get('sample_id')
        if not isinstance(sample_id, str) or not sample_id:
            raise SpecificationError('样品标识必须是非空字符串', location)
        if sample_id in samples:
            raise SpecificationError(f'样品标识重复：{sample_id}', location)
        attributes = []
        for attr in item.get('attributes', []):
            if not isinstance(attr, dict) or 'name' not in attr or 'values' not in attr:
                raise SpecificationError('属性声明需要 name 与 values', location)
            try:
                attributes.append(Attribute(attr['name'], attr['values']))
            except ValueError as exc:
                raise SpecificationError(str(exc), location) from None
        if not attributes:
            raise SpecificationError(f'样品 {sample_id} 至少需要一个属性', location)
        factors = [_parse_factor(factor, location)
                   for factor in item.get('priors', [])]
        evidence = tuple(parse_condition(condition)
                         for condition in item.get('evidence', []))
        samples[sample_id] = Sample(sample_id, tuple(attributes), tuple(factors), evidence)

    tests = {}
    for item in payload.get('tests', []):
        location = {'test': item.get('name')}
        test_name = item.get('name')
        if not isinstance(test_name, str) or not test_name:
            raise SpecificationError('测试名必须是非空字符串', location)
        if test_name in tests:
            raise SpecificationError(f'测试名重复：{test_name}', location)
        cost = item.get('cost')
        if not isinstance(cost, int) or isinstance(cost, bool) or cost <= 0:
            raise SpecificationError(f'测试 {test_name} 的费用必须是正整数', location)
        readings = []
        for reading_payload in item.get('readings', []):
            reading_name = reading_payload.get('name')
            if not isinstance(reading_name, str) or not reading_name:
                raise SpecificationError('读数名必须是非空字符串', location)
            conditions = [parse_condition(part)
                          for part in reading_payload.get('any_of', [])]
            if not conditions:
                raise SpecificationError(
                    f'读数 {reading_name} 至少需要一个 any_of 条件', location)
            readings.append(Reading(reading_name, tuple(conditions)))
        if not readings:
            raise SpecificationError(f'测试 {test_name} 至少需要一个读数', location)
        tests[test_name] = Test(test_name, cost, tuple(readings))

    classifiers = {}
    classifier_payloads = payload.get('classifiers', [])
    if not isinstance(classifier_payloads, list):
        raise SpecificationError('classifiers 必须是数组')
    for item in classifier_payloads:
        sample_id = item.get('sample_id')
        if sample_id not in samples:
            raise SpecificationError(
                f'分类目标引用未知样品 {sample_id}', {'sample': sample_id})
        classifiers[sample_id] = build_classifier(item, samples[sample_id])

    nodes = {}
    root = payload.get('plan', {}).get('root')
    node_payloads = payload.get('plan', {}).get('nodes', [])
    if not isinstance(root, str) or not root:
        raise SpecificationError('plan.root 必须是非空字符串')
    if not isinstance(node_payloads, list) or not node_payloads:
        raise SpecificationError('plan.nodes 必须是非空数组')
    for item in node_payloads:
        node_id = item.get('id')
        if not isinstance(node_id, str) or not node_id:
            raise SpecificationError('节点 id 必须是非空字符串', {'node': node_id})
        if node_id in nodes:
            raise SpecificationError(f'节点 id 重复：{node_id}', {'node': node_id})
        kind = item.get('kind')
        if kind == 'leaf':
            nodes[node_id] = LeafNode(node_id)
        elif kind == 'test':
            branches = item.get('branches')
            if not isinstance(branches, dict) or not branches:
                raise SpecificationError(
                    f'测试节点 {node_id} 需要非空 branches 映射', {'node': node_id})
            nodes[node_id] = TestNode(
                node_id, item.get('sample'), item.get('test'), dict(branches))
        else:
            raise SpecificationError(
                f'节点 {node_id} 的 kind 必须是 leaf 或 test', {'node': node_id})
    scheme = Scheme(nodes, root)
    return InspectionEngine(samples, tests, classifiers, scheme, budget)


def _fraction(value):
    return {'fraction': f'{value.numerator}/{value.denominator}',
            'decimal': float(value)}


def serialize(outcome):
    """把核算结果序列化为可 JSON 化的字典。"""
    pmf = []
    for cost in sorted(outcome.spend_pmf):
        pmf.append({'cost': cost, 'probability': _fraction(outcome.spend_pmf[cost])})
    return {
        'spend_pmf': pmf,
        'expected_misclassification_loss': _fraction(outcome.expected_loss),
        'probability_leaf': _fraction(outcome.p_leaf),
        'probability_budget_cutoff': _fraction(outcome.p_cutoff),
    }


def run_payload(payload):
    engine = load_problem(payload)
    return serialize(engine.run())


def main(argv=None):
    import argparse
    import sys
    from .errors import InspectionError
    parser = argparse.ArgumentParser(description='自适应复检方案费用与误判损失核算')
    parser.add_argument('input', nargs='?', help='JSON 问题声明；缺省读取标准输入')
    args = parser.parse_args(argv)
    try:
        if args.input:
            with open(args.input, encoding='utf-8') as handle:
                payload = json.load(handle)
        else:
            payload = json.load(sys.stdin)
        output = run_payload(payload)
    except InspectionError as exc:
        print(json.dumps({'error': exc.detail()}, ensure_ascii=False, indent=2,
                         sort_keys=True), file=sys.stderr)
        raise SystemExit(2)
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
