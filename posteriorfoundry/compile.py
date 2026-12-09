"""将逻辑定义转换为可安全复用的推断计划。"""
from types import MappingProxyType
from .ordering import order
from .scope import scopes
from .lower import lower
from .program import Program

def compile_circuit(definition):
    variables = {variable.name: variable for variable in definition.variables}
    if len(variables) != len(definition.variables):
        raise ValueError('duplicate variable names')
    sequence = order(definition.nodes, definition.root)
    ownership = scopes(definition.nodes, sequence, variables)
    operations = lower(definition.nodes, sequence, variables)
    return Program(definition, MappingProxyType(variables), sequence, MappingProxyType(ownership), operations)

