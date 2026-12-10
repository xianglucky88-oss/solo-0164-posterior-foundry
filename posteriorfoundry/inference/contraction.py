"""属性树之上的多副本张量收缩。

给定同一冻结电路的若干边缘化视图（副本），本模块计算

    sum_{x} prod_k view_k(x[C_k])

其中出现在 ``coupling`` 中的变量在所有副本间绑定同一状态并按状态联合求和，
其余变量在各副本内独立边缘化。整个过程沿属性树做记忆化动态规划，不展开任何
完整联合赋值表，复杂度是电路规模与副本数的多项式。

副本节点始终对齐到当前属性树节点的作用域；需要跨越树分割时，通过 ``project``
投影出带稳定标识的合成节点，避免不同副本或不同子问题之间的记忆化碰撞。
"""
from fractions import Fraction
from itertools import product


def contract(views, roots, tree, coupling, sizes):
    """收缩若干视图副本并返回精确的有理数结果。

    ``views`` 与 ``roots`` 等长：第 k 个视图的根节点标识为 ``roots[k]``。
    ``coupling`` 为需要跨副本绑定状态的变量集合；``sizes`` 给出每个变量的
    状态数。
    """
    coupling = frozenset(coupling)
    local = [dict(view.nodes) for view in views]
    synthetic = {}
    neutral_cache = {}

    def add_synthetic(copy, kind, scope, payload_key, build):
        key = (copy, kind, scope, payload_key)
        identity = synthetic.get(key)
        if identity is None:
            identity = len(local[copy])
            synthetic[key] = identity
            local[copy][identity] = build()
        return identity

    def neutral(copy, scope):
        key = (copy, scope)
        identity = neutral_cache.get(key)
        if identity is None:
            identity = add_synthetic(
                copy, 'const', scope, ('neutral',),
                lambda: {'kind': 'const', 'scope': scope, 'value': Fraction(1)})
            neutral_cache[key] = identity
        return identity

    def project(copy, identity, scope):
        node = local[copy][identity]
        if node['scope'] == scope:
            return identity
        if not (node['scope'] & scope):
            return neutral(copy, scope)
        kind = node['kind']
        if kind == 'prod':
            picked = tuple(project(copy, child, scope) for child in node['children']
                           if local[copy][child]['scope'] & scope)
            picked = tuple(child for child in picked
                           if local[copy][child]['kind'] != 'const'
                           or local[copy][child]['value'] != 1
                           or local[copy][child]['scope'] == scope)
            if not picked:
                return neutral(copy, scope)
            if len(picked) == 1 and local[copy][picked[0]]['scope'] == scope:
                return picked[0]
            return add_synthetic(
                copy, 'prod', scope, picked,
                lambda picked=picked: {'kind': 'prod', 'scope': scope, 'children': picked})
        if kind == 'mix':
            branches = tuple((weight, project(copy, child, scope))
                             for weight, child in node['branches'])
            child_ids = tuple(child for _, child in branches)
            return add_synthetic(
                copy, 'mix', scope, child_ids,
                lambda branches=branches: {'kind': 'mix', 'scope': scope, 'branches': branches})
        if kind == 'leaf':
            return identity
        return neutral(copy, scope)

    memo = {}

    def dp(vtree, states):
        key = (id(vtree), states)
        if key in memo:
            return memo[key]
        if vtree.is_leaf:
            value = _leaf_value(vtree, states, local, coupling, sizes)
            memo[key] = value
            return value
        kinds = tuple(local[copy][identity]['kind'] for copy, identity in states)
        if 'mix' in kinds:
            value = _mixture_value(vtree, states, local, dp)
            memo[key] = value
            return value
        value = _product_value(vtree, states, local, project, dp, add_synthetic)
        memo[key] = value
        return value

    entry = tuple((copy, root) for copy, root in enumerate(roots))
    return dp(tree, entry)


def _leaf_value(vtree, states, local, coupling, sizes):
    variable = vtree.variable
    scalar_factor = Fraction(1)
    tuples = []
    pinned_states = []
    for copy, identity in states:
        node = local[copy][identity]
        if node['kind'] == 'const':
            scalar_factor *= node['value']
        else:
            assert node['kind'] == 'leaf' and node['variable'] == variable
            tuples.append(node['weights'])
            if node.get('pinned') is not None:
                pinned_states.append(node['pinned'])
    if not tuples:
        return scalar_factor
    # 证据钉入的叶节点只允许观测状态：各副本必须落在同一状态，且不能对状态求和，
    # 否则会把被证据清零的状态重新计入质量。
    if len(pinned_states) == len(tuples):
        if len(set(pinned_states)) != 1:
            return Fraction(0)
        state = pinned_states[0]
        result = scalar_factor
        for weights in tuples:
            result *= weights[state]
        return result
    if variable in coupling:
        total = Fraction(0)
        for state in range(sizes[variable]):
            term = Fraction(1)
            for weights in tuples:
                term *= weights[state]
            total += term
        return scalar_factor * total
    # 未耦合变量在各副本内独立边缘化：先对每个叶自身求和，再跨副本相乘。
    total = scalar_factor
    for weights in tuples:
        total *= sum(weights)
    return total


def _mixture_value(vtree, states, local, dp):
    options = []
    for copy, identity in states:
        node = local[copy][identity]
        if node['kind'] == 'mix':
            assert node['scope'] == vtree.scope
            options.append(tuple((weight, (copy, child)) for weight, child in node['branches']))
        else:
            options.append(((Fraction(1), (copy, identity)),))
    total = Fraction(0)
    for combo in product(*options):
        weight = Fraction(1)
        descendants = []
        for branch_weight, tagged in combo:
            weight *= branch_weight
            descendants.append(tagged)
        branch_value = dp(vtree, tuple(descendants))
        # 证据钉入后整条分支可能严格为零：跳过零贡献，避免无意义的合成状态膨胀，
        # 同时保证零质量分支不会被错误地并入其他分支。
        if branch_value == 0:
            continue
        total += weight * branch_value
    return total


def _product_value(vtree, states, local, project, dp, add_synthetic):
    neutral_factor = Fraction(1)
    left_parts = []
    right_parts = []
    for copy, identity in states:
        node = local[copy][identity]
        assert node['scope'] == vtree.scope
        if node['kind'] == 'const':
            neutral_factor *= node['value']
            continue
        assert node['kind'] == 'prod'
        left_children = tuple(project(copy, child, vtree.left.scope)
                              for child in node['children']
                              if local[copy][child]['scope'] & vtree.left.scope)
        right_children = tuple(project(copy, child, vtree.right.scope)
                               for child in node['children']
                               if local[copy][child]['scope'] & vtree.right.scope)
        left_parts.append((copy, left_children))
        right_parts.append((copy, right_children))

    def side(side_tree, parts):
        side_states = []
        for copy, children in parts:
            children = tuple(child for child in children
                             if not (local[copy][child]['kind'] == 'const'
                                     and local[copy][child]['value'] == 1))
            if not children:
                continue
            if len(children) == 1 and local[copy][children[0]]['scope'] == side_tree.scope:
                side_states.append((copy, children[0]))
            else:
                synthetic = add_synthetic(
                    copy, 'prod', side_tree.scope, tuple(children),
                    lambda children=children: {
                        'kind': 'prod', 'scope': side_tree.scope, 'children': children})
                side_states.append((copy, synthetic))
        if not side_states:
            return Fraction(1)
        return dp(side_tree, tuple(side_states))

    return neutral_factor * side(vtree.left, left_parts) * side(vtree.right, right_parts)
