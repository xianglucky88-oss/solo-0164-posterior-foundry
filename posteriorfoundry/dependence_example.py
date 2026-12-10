"""生成满足二叉属性树契约的联合依赖查询示例电路。

示例电路的每个乘积节点都按属性树 ``(tone, (surface, shape))`` 的左右子树分解，
可直接用于联合依赖距离与多站合并工作流。所有概率表在输入侧归一化，混合权重
同样求和为一，因此编译与精确收缩都能复现稳定结果。
"""
from .compile import compile_circuit
from .definition import Definition
from .domain import Variable
from .node import Leaf, Product, Mixture
from .vtree import build_vtree


def dependence_example():
    """返回 ``(program, vtree)``：四状态词表上的双分量混合电路与属性树。"""
    variables = (Variable('tone', ('bright', 'dull')),
                 Variable('surface', ('smooth', 'rough')),
                 Variable('shape', ('round', 'long')))
    nodes = {
        'bright': Leaf('tone', (.85, .15)),
        'dull': Leaf('tone', (.25, .75)),
        'smooth': Leaf('surface', (.9, .1)),
        'rough': Leaf('surface', (.2, .8)),
        'round': Leaf('shape', (.3, .7)),
        'long': Leaf('shape', (.6, .4)),
        # 内层乘积按 surface|shape 分割，外层乘积按 tone|(surface,shape) 分割。
        'finish_high': Product(('smooth', 'round')),
        'finish_low': Product(('rough', 'long')),
        'high': Product(('bright', 'finish_high')),
        'low': Product(('dull', 'finish_low')),
        'root': Mixture(('high', 'low'), (.6, .4)),
    }
    program = compile_circuit(Definition(variables, nodes, 'root'))
    tree = build_vtree(variables, ('tone', ('surface', 'shape')))
    return program, tree
