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
from .trajectory.demo import run_self_check, run_fit_demo

CASES = ('compile', 'likelihood', 'marginals', 'flow', 'sample', 'mode', 'batch',
         'fit', 'fit_prior', 'invalid_scope', 'trajectory', 'trajectory_fit')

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
    if case == 'mode':
        assignment, log_joint = mode(program, evidence)
        return {'assignment': assignment, 'log_joint': log_joint}
    if case == 'batch':
        return list(score_records(program, data))
    if case in ('fit', 'fit_prior'):
        updated, history = fit(program, data, 3, pseudocount=.2 if case == 'fit_prior' else 0)
        return {'history': history, 'marginals': marginals(updated, evidence)}
    if case == 'trajectory':
        return run_self_check()
    if case == 'trajectory_fit':
        return run_fit_demo()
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
    parser.add_argument('case', nargs='?', choices=CASES)
    selection = parser.parse_args().case
    for case in (selection,) if selection else CASES:
        print(json.dumps({'workflow': case, 'result': run(case)}, sort_keys=True))

if __name__ == '__main__':
    main()

