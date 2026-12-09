"""命中计数生成多项式上的前向/反向电路求值。

一次筛选规则要求 m 个不同属性中至少 k 个命中。为避免展开全部属性组合，
在电路前向传播中为每个节点维护一个对数域生成多项式

    G(z) = sum_d log-mass_d * z^d

其中 d 是该子电路证据下已命中的筛选属性数。叶节点根据变量是否被记录、
记录状态是否可接受，把质量放到 0 次或 1 次系数；未记录的筛选变量在两个
系数上都保留质量（全部可能解释）。乘积做多项式卷积，混合做系数级
log-sum-exp。反向传播按命中次数逐系数回传概率质量，给出每个混合节点
各分支在根事件下承担的概率质量，用于 Logit 坐标梯度。
"""
from math import exp, fsum, log

from ..instructions import LeafOp, ProductOp, MixtureOp
from ..logmath import ZERO, logaddexp, logsumexp


def build_rule_index(program, center):
    """把规则变量映射到可接受状态坐标集合。"""
    indexed = []
    for rule in center.rules:
        if rule.variable not in program.variables:
            raise ValueError(f'rule variable not in circuit: {rule.variable}')
        states = program.variables[rule.variable].states
        try:
            coordinates = frozenset(states.index(value) for value in rule.acceptable)
        except ValueError:
            raise ValueError(
                f'center {center.center_id!r} accepts an unknown state on {rule.variable}') from None
        if rule.needed == 0:
            # needed == 0 的约束恒不命中，不进入命中计数。
            continue
        indexed.append((rule.variable, coordinates))
    return tuple(indexed)


def _empty_polynomial(degree):
    return [ZERO] * (degree + 1)


def polynomial_forward(program, observed, rule_index, degree):
    """返回每个指令节点的命中计数对数生成多项式。

    ``observed`` 为已编码的状态坐标映射；未出现的变量按未观测处理。
    """
    rule_by_variable = {variable: coordinates for variable, coordinates in rule_index}
    scores = []
    for op in program.operations:
        if isinstance(op, LeafOp):
            poly = _empty_polynomial(degree)
            state = observed.get(op.variable)
            if state is None:
                coordinates = rule_by_variable.get(op.variable)
                if coordinates is None:
                    # 非筛选变量：对全部状态求和，质量全部落在零次系数。
                    poly[0] = logsumexp(op.log_probabilities)
                else:
                    miss = ZERO
                    hit = ZERO
                    for coordinate, log_probability in enumerate(op.log_probabilities):
                        if coordinate in coordinates:
                            hit = logaddexp(hit, log_probability)
                        else:
                            miss = logaddexp(miss, log_probability)
                    poly[0] = miss
                    poly[1] = hit
            else:
                coordinates = rule_by_variable.get(op.variable)
                shift = 1 if (coordinates is not None and state in coordinates) else 0
                poly[shift] = op.log_probabilities[state]
        elif isinstance(op, ProductOp):
            # 乘积的单位元是零次系数上的单位质量 log(1)=0。
            poly = _empty_polynomial(degree)
            poly[0] = 0.0
            for child in op.children:
                child_poly = scores[child]
                merged = _empty_polynomial(degree)
                for left_degree, left_mass in enumerate(poly):
                    if left_mass == ZERO:
                        continue
                    for right_degree, right_mass in enumerate(child_poly):
                        total_degree = left_degree + right_degree
                        if total_degree > degree or right_mass == ZERO:
                            continue
                        merged[total_degree] = logaddexp(
                            merged[total_degree], left_mass + right_mass)
                poly = merged
        else:
            poly = _empty_polynomial(degree)
            for child, log_weight in zip(op.children, op.log_weights):
                for hit_degree, mass in enumerate(scores[child]):
                    if mass == ZERO:
                        continue
                    poly[hit_degree] = logaddexp(poly[hit_degree], log_weight + mass)
        scores.append(tuple(poly))
    return tuple(scores)


def _probability_polynomial(log_poly):
    return tuple(exp(value) if value != ZERO else 0.0 for value in log_poly)


def _convolve(left, right, degree):
    merged = [0.0] * (degree + 1)
    for left_degree, left_mass in enumerate(left):
        if not left_mass:
            continue
        for right_degree, right_mass in enumerate(right):
            total_degree = left_degree + right_degree
            if total_degree <= degree and right_mass:
                merged[total_degree] += left_mass * right_mass
    return merged


def polynomial_reverse(program, polynomials, root_degrees):
    """在根事件（保留的命中次数集合）下反向传播联合概率流。

    返回以事件联合质量为口径的绝对概率流：根节点逐次数访问量直接取前向
    联合质量（总和为 P(事件)），混合分支责任为 P(分支, 事件)。需要条件口径
    （根访问量归一化为 1）时，调用方按返回的 ``event_mass`` 整体缩放即可。
    """
    size = len(program.operations)
    degree = len(polynomials[-1]) - 1
    probability_polys = tuple(_probability_polynomial(poly) for poly in polynomials)
    event_mass = fsum(probability_polys[-1][root_degree]
                      for root_degree in root_degrees)

    visits = [[0.0] * (degree + 1) for _ in range(size)]
    if event_mass > 0.0:
        for root_degree in root_degrees:
            visits[-1][root_degree] = probability_polys[-1][root_degree]
    branch_mass = {}
    for index in range(size - 1, -1, -1):
        op = program.operations[index]
        if isinstance(op, LeafOp):
            continue
        if isinstance(op, ProductOp):
            _backprop_product(op, index, probability_polys, visits, degree)
        else:
            _backprop_mixture(op, index, probability_polys, visits, branch_mass)
    totals = tuple(fsum(node_visits) for node_visits in visits)
    return totals, branch_mass, event_mass


def _backprop_product(op, index, probability_polys, visits, degree):
    children = tuple(probability_polys[child] for child in op.children)
    prefix = [[0.0] * (degree + 1)]
    prefix[0][0] = 1.0
    for child in children:
        prefix.append(_convolve(prefix[-1], child, degree))
    suffix = [[0.0] * (degree + 1)]
    suffix[0][0] = 1.0
    for child in reversed(children):
        suffix.append(_convolve(suffix[-1], child, degree))
    node_visits = visits[index]
    for position, child in enumerate(op.children):
        before = prefix[position]
        after = suffix[len(op.children) - 1 - position]
        sibling = _convolve(before, after, degree)
        child_visits = visits[child]
        for total_degree, incoming in enumerate(node_visits):
            if not incoming:
                continue
            node_mass = probability_polys[index][total_degree]
            if not node_mass:
                continue
            for child_degree, child_mass in enumerate(children[position]):
                sibling_degree = total_degree - child_degree
                if sibling_degree < 0 or not child_mass:
                    continue
                sibling_mass = sibling[sibling_degree]
                if sibling_mass:
                    child_visits[child_degree] += (
                        incoming * child_mass * sibling_mass / node_mass)


def _backprop_mixture(op, index, probability_polys, visits, branch_mass):
    node_visits = visits[index]
    allocated = [0.0] * len(op.children)
    for hit_degree, incoming in enumerate(node_visits):
        if not incoming:
            continue
        node_mass = probability_polys[index][hit_degree]
        if not node_mass:
            continue
        for branch, (child, log_weight) in enumerate(
                zip(op.children, op.log_weights)):
            child_mass = probability_polys[child][hit_degree]
            if not child_mass:
                continue
            contribution = incoming * exp(log_weight) * child_mass / node_mass
            allocated[branch] += contribution
            visits[child][hit_degree] += contribution
    branch_mass[index] = tuple(allocated)


def evaluate(program, observed, rule_index, degree, pass_threshold):
    """一次查询给出通过质量、记录联合质量与通过条件下的混合分支责任。

    - ``log_pass``：通过事件在模型下的对数概率（对未观测属性边缘化）；
    - ``log_joint``：观测记录与通过同时成立的对数概率；
    - ``log_record``：观测记录本身的对数概率。
    反向流在根事件（通过次数集合）下传播，因此访问质量与分支责任都以
    ``记录 ∩ 通过`` 为条件，直接服务条件损失的 Logit 梯度。
    """
    polynomials = polynomial_forward(program, observed, rule_index, degree)
    probability_polys = tuple(_probability_polynomial(poly) for poly in polynomials)
    pass_degrees = tuple(range(pass_threshold, degree + 1))
    joint_visits, joint_branches, joint_mass = polynomial_reverse(
        program, polynomials, pass_degrees)
    record_mass = fsum(probability_polys[-1])
    # 通过事件质量：空证据下根多项式的通过次数系数。
    marginal_polys = polynomial_forward(program, {}, rule_index, degree)
    marginal_prob = tuple(_probability_polynomial(poly) for poly in marginal_polys)
    pass_mass = fsum(marginal_prob[-1][hit_degree] for hit_degree in pass_degrees)
    return {
        'polynomials': polynomials,
        'probability_polys': probability_polys,
        'log_pass': log(pass_mass) if pass_mass > 0.0 else ZERO,
        'log_joint': log(joint_mass) if joint_mass > 0.0 else ZERO,
        'log_record': log(record_mass) if record_mass > 0.0 else ZERO,
        'pass_visits': joint_visits,
        'pass_branches': joint_branches,
    }
