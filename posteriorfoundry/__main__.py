"""以标准输入样例展示各阶段输出。"""
import argparse
import json
from random import Random
from . import Definition, Product, compile_circuit, fit, log_likelihood, marginals
from .inference.batch import score_records
from .inference.condition import condition
from .inference.enumerate import mode
from .example import example
from .inference.flow import reverse
from .inspect import describe
from .inference.sampling import samples
from .inference.scenarios import ScenarioRegistry

CASES = ('compile', 'likelihood', 'marginals', 'flow', 'sample', 'recheck', 'mode',
         'batch', 'fit', 'fit_prior', 'invalid_scope')
# 额外的别名工作流名（仅在显式指定时运行，避免默认全量输出重复）。
ALIAS_CASES = {'scenarios': 'recheck'}

def recheck_demo():
    """多个查询分批交错补取无放回场景，并演示快照恢复与耗尽报告。"""
    program = example()
    registry = ScenarioRegistry(program, model_version='example-v1')
    registry.register('review-tone', {'tone': 'bright'}, seed=20260101)
    registry.register('review-surface', {'surface': 'smooth'}, seed=4242)
    # 第一批交错补取：每个查询各取 2 个。
    first_batch = registry.take_many((('review-tone', 2), ('review-surface', 2)))
    snapshot = registry.state()
    # 保存后恢复到新的注册表，再交错补取剩余批次。
    restored = ScenarioRegistry.restore(program, snapshot)
    second_batch = restored.take_many((('review-tone', 3), ('review-surface', 3)))
    deliveries = [d.to_dict() for d in (*first_batch, *second_batch)]
    return {
        'model_version': registry.model_version,
        'queries': {qid: restored.status(qid) for qid in restored.query_ids()},
        'deliveries': deliveries,
    }

def run(case):
    program = example()
    evidence = {'tone': 'bright'}
    data = (evidence, {'tone': 'dull', 'surface': 'rough'}, {'shape': 'round'},
            {'tone': 'bright', 'surface': 'smooth'}, {'surface': 'smooth'})
    if case == 'compile':
        return describe(program)
    if case == 'likelihood':
        return log_likelihood(program, evidence)
    if case == 'marginals':
        return marginals(program, evidence)
    if case == 'flow':
        trace = condition(program, evidence)
        visits, branches = reverse(program, trace.log_scores)
        return {'node_mass': dict(zip(program.order, visits)), 'branches': branches}
    if case == 'sample':
        return list(samples(program, evidence, 4, Random(7)))
    if case == 'recheck':
        return recheck_demo()
    if case == 'mode':
        assignment, log_joint = mode(program, evidence)
        return {'assignment': assignment, 'log_joint': log_joint}
    if case == 'batch':
        return list(score_records(program, data))
    if case in ('fit', 'fit_prior'):
        updated, history = fit(program, data, 3, pseudocount=.2 if case == 'fit_prior' else 0)
        return {'history': history, 'marginals': marginals(updated, evidence)}
    nodes = dict(program.definition.nodes)
    nodes['high'] = Product(('bright', 'dull', 'smooth', 'shape'))
    nodes['low'] = Product(('dull', 'rough', 'shape'))
    try:
        compile_circuit(Definition(program.definition.variables, nodes, 'root'))
    except ValueError as exc:
        return str(exc)
    raise RuntimeError('overlapping product scopes unexpectedly accepted')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('case', nargs='?', choices=CASES + tuple(ALIAS_CASES))
    selection = parser.parse_args().case
    if selection in ALIAS_CASES:
        selection = ALIAS_CASES[selection]
    for case in (selection,) if selection else CASES:
        print(json.dumps({'workflow': case, 'result': run(case)}, sort_keys=True))

if __name__ == '__main__':
    main()

