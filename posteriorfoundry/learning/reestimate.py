"""从期望计数发布新参数并重建对应指令表。"""
from dataclasses import replace
from ..compile import compile_circuit
from ..definition import Definition
from ..node import Leaf, Mixture
from ..probability import normalize

def reestimate(program, totals, pseudocount):
    snapshot = program.definition
    nodes = dict(snapshot.nodes)
    for index, row in totals.items():
        key = program.order[index]
        old = nodes[key]
        if isinstance(old, Leaf):
            nodes[key] = Leaf(old.variable, normalize(row, old.probabilities, pseudocount))
        else:
            # replace 保留 Mixture 上可选的 recipe/options 共享标注。
            nodes[key] = replace(old, weights=normalize(row, old.weights, pseudocount))
    return compile_circuit(Definition(snapshot.variables, nodes, snapshot.root))
