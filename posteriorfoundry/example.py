"""生成具有共享叶及部分观测的离线示例。"""
from .compile import compile_circuit
from .definition import Definition
from .domain import Variable
from .node import Leaf, Product, Mixture

def example():
    variables = (Variable('tone', ('bright', 'dull')), Variable('surface', ('smooth', 'rough')),
                 Variable('shape', ('round', 'long')))
    nodes = {'bright': Leaf('tone', (.85, .15)), 'dull': Leaf('tone', (.25, .75)),
             'smooth': Leaf('surface', (.9, .1)), 'rough': Leaf('surface', (.2, .8)),
             'shape': Leaf('shape', (.3, .7)), 'high': Product(('bright','smooth','shape')),
             'low': Product(('dull','rough','shape')), 'root': Mixture(('high','low'), (.6, .4))}
    return compile_circuit(Definition(variables, nodes, 'root'))

