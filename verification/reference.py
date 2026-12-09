"""独立参考实现：枚举全部完整赋值，不依赖多项式引擎。"""
from itertools import product
from math import log, exp, inf

from posteriorfoundry.logmath import ZERO


def all_assignments(program):
    variables = tuple(program.variables.values())
    for states in product(*(variable.states for variable in variables)):
        yield dict(zip((variable.name for variable in variables), states))


def assignment_log_probability(program, assignment):
    from posteriorfoundry.inference.likelihood import log_likelihood
    return log_likelihood(program, assignment)


def record_compatible(assignment, observed):
    return all(assignment.get(name) == state for name, state in observed.items())


def rule_hits(assignment, center):
    hits = 0
    for rule in center.rules:
        if rule.needed == 1 and assignment[rule.variable] in rule.acceptable:
            hits += 1
    return hits


def passes(assignment, center):
    if not center.has_filter:
        return True
    return rule_hits(assignment, center) >= center.required_matches


def reference_center(program, center, samples):
    """返回 (逐样品结果, 模型下通过总质量)。

    逐样品元组为 (sample_id, pass_given_record, log_conditional,
    pass_mass, record_mass, joint_mass)；不可估计或不相容时概率字段为 None。
    """
    assignments = tuple(all_assignments(program))
    log_weights = []
    for assignment in assignments:
        log_weights.append(assignment_log_probability(program, assignment))

    # 规则事件在模型下的总质量 P(pass)
    pass_mass = 0.0
    for assignment, log_weight in zip(assignments, log_weights):
        if log_weight != ZERO and passes(assignment, center):
            pass_mass += exp(log_weight)

    out = []
    for sample in samples:
        record_mass = 0.0
        joint_mass = 0.0
        for assignment, log_weight in zip(assignments, log_weights):
            if log_weight == ZERO or not record_compatible(assignment, sample.observed):
                continue
            record_mass += exp(log_weight)
            if passes(assignment, center):
                joint_mass += exp(log_weight)
        if not center.has_filter:
            pass_given_record = 1.0
            log_conditional = log(record_mass) if record_mass > 0 else ZERO
        elif pass_mass == 0.0:
            out.append((sample.sample_id, None, None, pass_mass, record_mass,
                        joint_mass))
            continue
        elif record_mass == 0.0:
            out.append((sample.sample_id, 0.0, ZERO, pass_mass, record_mass,
                        joint_mass))
            continue
        else:
            pass_given_record = joint_mass / record_mass
            log_conditional = (log(joint_mass / pass_mass)
                               if joint_mass > 0 else ZERO)
        out.append((sample.sample_id, pass_given_record, log_conditional,
                    pass_mass, record_mass, joint_mass))
    return out, pass_mass


def reference_gradient(program, center, samples, gradient_node, epsilon=1e-7):
    """有限差分梯度：对正权重 Logit 逐个扰动并重新归一化。"""
    node_index = program.order.index(gradient_node)
    op = program.operations[node_index]
    positive = tuple(i for i, lw in enumerate(op.log_weights) if lw != ZERO)

    def loss_with_logits(positive_logits):
        from posteriorfoundry.definition import Definition
        from posteriorfoundry.node import Mixture
        from posteriorfoundry.compile import compile_circuit
        # 结构零分支固定为零权重，只对正权重选项做 Softmax。
        largest = max(positive_logits)
        exps = [exp(v - largest) for v in positive_logits]
        partition = sum(exps)
        positive_weights = [v / partition for v in exps]
        weights = []
        positive_iter = iter(positive_weights)
        for log_weight in op.log_weights:
            if log_weight == ZERO:
                weights.append(0.0)
            else:
                weights.append(next(positive_iter))
        nodes = dict(program.definition.nodes)
        old = nodes[gradient_node]
        nodes[gradient_node] = Mixture(old.children, tuple(weights))
        rebuilt = compile_circuit(
            Definition(program.definition.variables, nodes, program.definition.root))
        from posteriorfoundry.intake.scoring import score_center
        result = score_center(rebuilt, center, samples, gradient_node)
        return result.batch_loss

    base_logits = [op.log_weights[i] for i in positive]
    base_loss = loss_with_logits(list(base_logits))
    gradients = []
    for local in range(len(positive)):
        bumped = list(base_logits)
        bumped[local] += epsilon
        bumped_loss = loss_with_logits(bumped)
        gradients.append((bumped_loss - base_loss) / epsilon)
    return base_loss, positive, gradients
