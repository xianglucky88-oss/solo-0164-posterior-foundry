"""按已发布中心规则对同一冻结电路做条件评分。

交付量：

- 逐样品的入库通过概率 P(pass | record) 与通过条件下观测记录的对数概率
  log P(record | pass)；规则有支持但记录与规则不相容时后者为负无穷。
- 整批等权平均负对数分数；任一记录为负无穷时整批损失为正无穷。
- 损失有限时，指定混合节点正权重选项在 Logit 坐标下的条件批损失梯度，
  结构零固定不参与；结果无穷或不可估计时无可提交梯度。
- 任一纳入中心不可估计时整批均值标记不可估计，其他中心结果照常保留。
"""
from dataclasses import dataclass
from math import fsum, exp, isfinite, inf

from ..inference.evidence import encode
from ..inference.forward import forward
from ..inference.flow import reverse as scalar_reverse
from ..instructions import MixtureOp
from ..logmath import ZERO
from .polynomial import build_rule_index, evaluate
from .rules import QCCenter, BatchDeclaration


@dataclass(frozen=True)
class SampleScore:
    sample_id: str
    pass_probability: float
    log_conditional: float


@dataclass(frozen=True)
class IntakeResult:
    """单个中心对整批样品的评分结果。

    ``estimable`` 为 False 表示规则事件在模型下无支持（P(pass)=0）。
    """
    center_id: str
    version: str
    estimable: bool
    samples: tuple[SampleScore, ...]
    batch_loss: float
    gradient: dict | None


@dataclass(frozen=True)
class BatchReport:
    batch_id: str
    releasable: bool
    centers: tuple[IntakeResult, ...]
    mean_loss: float
    estimable: bool


def _encode_record(program, record):
    return encode(program, dict(record.observed))


def _positive_positions(op):
    return tuple(position for position, log_weight in enumerate(op.log_weights)
                 if log_weight != ZERO)


def _positive_softmax(op, positive):
    """仅对正权重选项做 Softmax，结构零固定不参与。"""
    logits = tuple(op.log_weights[position] for position in positive)
    largest = max(logits)
    exp_logits = tuple(exp(value - largest) for value in logits)
    partition = fsum(exp_logits)
    return tuple(value / partition for value in exp_logits)


def _logit_gradient(program, node_index, sample_flows, marginal_flow, n_samples):
    """条件批损失对混合节点正权重 Logit 的梯度。

    条件损失 L = (1/N) sum [log P(pass) - log P(record,pass)]。概率电路对混合
    节点 M 正权重选项 b 的标准对数似然梯度为 C'_b(E) - q_b V'_M(E)，其中 q_b
    是 M 的正权重 Softmax 概率，V'_M、C'_b 是事件 E 下归一化（根访问量为 1）
    反向流的节点访问次数与分支期望质量。逐样品条件损失梯度：

        dL_E/d log z_b = (1/N)[ (C'_b(pass) - q_b V'_M(pass))
                                 - (C'_b(E) - q_b V'_M(E)) ]

    根节点 V'=1 时退化为责任之差 r_b(pass)-r_b(E)；嵌套或被共享的混合节点
    V'<1，必须用完整计数形式。输入反向流以联合质量为口径（根访问量为事件
    概率 P(E)），此处先除以 P(E) 归一化。结构零分支不参与。
    """
    op = program.operations[node_index]
    positive = _positive_positions(op)
    softmax = _positive_softmax(op, positive)

    def normalized(flow):
        visits, branches = flow
        root_mass = visits[-1]
        if root_mass <= 0.0:
            return visits, branches
        scale = 1.0 / root_mass
        norm_visits = tuple(value * scale for value in visits)
        norm_branches = {
            index: tuple(value * scale for value in allocated)
            for index, allocated in branches.items()}
        return norm_visits, norm_branches

    marginal_visits, marginal_branches = normalized(marginal_flow)
    marginal_node = marginal_visits[node_index]
    marginal_allocated = marginal_branches.get(node_index,
                                               (0.0,) * len(op.children))
    gradient = [0.0] * len(positive)
    for raw_visits, raw_branches in sample_flows:
        visits, branches = normalized((raw_visits, raw_branches))
        node_visits = visits[node_index]
        allocated = branches.get(node_index, (0.0) * len(op.children))
        for local, branch in enumerate(positive):
            marginal_term = (marginal_allocated[branch]
                             - softmax[local] * marginal_node)
            joint_term = allocated[branch] - softmax[local] * node_visits
            gradient[local] += (marginal_term - joint_term) / n_samples
    return {program.order[node_index]: {
        'positive_branches': positive,
        'logit_gradient': tuple(gradient),
    }}


def score_center(program, center, samples, gradient_node=None):
    """对单个中心规则评分一批样品。"""
    if not isinstance(center, QCCenter):
        raise ValueError('center must be a QCCenter rule')
    node_index = None
    if gradient_node is not None:
        if gradient_node not in program.order:
            raise ValueError(f'unknown gradient node: {gradient_node}')
        node_index = program.order.index(gradient_node)
        if not isinstance(program.operations[node_index], MixtureOp):
            raise ValueError(f'gradient node {gradient_node!r} is not a mixture')

    sample_scores = []
    terms = []
    has_infinite = False
    marginal_flow = None

    if not center.has_filter:
        # 无筛选中心：入库事件恒成立，条件对数概率即普通对数似然。
        estimable = True
        # 边缘通过事件即全模型，取空证据的标量反向流。
        marginal_scores = forward(program, {})
        marginal_flow = scalar_reverse(program, marginal_scores)
        for sample in samples:
            encoded = _encode_record(program, sample)
            scores = forward(program, encoded)
            visits, branches = scalar_reverse(program, scores)
            log_record = scores[-1]
            if log_record == ZERO:
                has_infinite = True
                log_conditional = ZERO
            else:
                log_conditional = log_record
            sample_scores.append(SampleScore(sample.sample_id, 1.0, log_conditional))
            terms.append((log_conditional, visits, branches))
    else:
        rule_index = build_rule_index(program, center)
        degree = len(rule_index)
        threshold = center.required_matches
        # 规则本身在模型下是否有支持：对全部属性边缘化（空证据）后，
        # 通过事件的总质量是否为正。为零则该中心不可估计。
        support = evaluate(program, {}, rule_index, degree, threshold)
        estimable = support['log_pass'] != ZERO
        # 边缘通过事件 P(pass) 的反向流，给出 P(b|pass)。
        marginal_flow = (support['pass_visits'], support['pass_branches'])
        for sample in samples:
            encoded = _encode_record(program, sample)
            result = evaluate(program, encoded, rule_index, degree, threshold)
            log_joint = result['log_joint']
            log_record = result['log_record']
            log_pass = support['log_pass']
            if not estimable:
                sample_scores.append(SampleScore(sample.sample_id, 0.0, ZERO))
                terms.append((ZERO, result['pass_visits'], result['pass_branches']))
                continue
            if log_record == ZERO:
                # 记录本身在模型下无支持，条件概率不可定义，视为不相容。
                has_infinite = True
                sample_scores.append(SampleScore(sample.sample_id, 0.0, ZERO))
                terms.append((ZERO, result['pass_visits'], result['pass_branches']))
                continue
            pass_probability = exp(log_joint - log_record)
            if log_joint == ZERO:
                # 规则有模型支持，但该记录与规则不相容。
                has_infinite = True
                log_conditional = ZERO
            else:
                # log P(record | pass) = log P(record, pass) - log P(pass)
                log_conditional = log_joint - log_pass
            sample_scores.append(SampleScore(sample.sample_id, pass_probability,
                                             log_conditional))
            terms.append((log_conditional, result['pass_visits'],
                          result['pass_branches']))

    gradient = None
    if not estimable:
        batch_loss = inf
    elif has_infinite:
        batch_loss = inf
    else:
        n_samples = len(samples)
        batch_loss = fsum(-entry[0] for entry in terms) / n_samples
        if node_index is not None:
            sample_flows = [(visits, branches) for _, visits, branches in terms]
            gradient = _logit_gradient(program, node_index, sample_flows,
                                       marginal_flow, n_samples)

    return IntakeResult(center.center_id, center.version, estimable,
                        tuple(sample_scores), batch_loss, gradient)


def score_batch(program, declaration):
    """对批声明中的全部中心评分并汇总整批等权均值。"""
    if not isinstance(declaration, BatchDeclaration):
        raise ValueError('declaration must be a BatchDeclaration')
    if not declaration.releasable():
        raise ValueError('batch declaration is missing identities or rule versions')
    results = tuple(
        score_center(program, center, declaration.samples, declaration.gradient_node)
        for center in declaration.centers)
    all_estimable = all(result.estimable for result in results)
    finite_losses = tuple(result.batch_loss for result in results
                          if result.estimable and isfinite(result.batch_loss))
    if not all_estimable or not finite_losses:
        mean_loss = inf
    else:
        mean_loss = fsum(finite_losses) / len(finite_losses)
    return BatchReport(declaration.batch_id, True, results, mean_loss, all_estimable)
