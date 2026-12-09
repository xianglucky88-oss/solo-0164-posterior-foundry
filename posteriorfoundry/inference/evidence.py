"""将部分观测编码为变量状态坐标。"""
def encode(program, observed):
    result = {}
    for name, state in observed.items():
        if name not in program.variables:
            raise ValueError(f'unknown observed variable: {name}')
        try:
            result[name] = program.variables[name].states.index(state)
        except ValueError:
            raise ValueError(f'unknown state {state!r} for {name}') from None
    return result

