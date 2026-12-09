"""独立暴力参考实现（仅供测试比对）。

与生产引擎刻意保持不同的实现路线：直接枚举每件样品属性空间的全部
联合赋值做加权前向递归。测试用它与变量消除引擎逐值比对，绝对误差
必须不超过 1e-9。该模块不会被生产代码导入。
"""
from fractions import Fraction
from itertools import product

from reinspection.domain import Condition, Reading
from reinspection.scheme import LeafNode, TestNode


def _key(assignment):
    return tuple(sorted(assignment.items()))


def _assignment_weight(sample, assignment):
    weight = Fraction(1)
    for factor in sample.priors:
        weight *= factor.get(assignment)
    return weight


def _satisfies_evidence(sample, assignment):
    return all(condition.satisfies(assignment) for condition in sample.evidence)


def _label_probabilities(sample, classifier, weighted_keys, evidence_weight):
    probabilities = {label: Fraction(0) for label in classifier.labels}
    if classifier.is_attribute_target:
        for key, weight in weighted_keys:
            assignment = dict(key)
            probabilities[assignment[classifier.target]] += weight
    else:
        for key, weight in weighted_keys:
            assignment = dict(key)
            for label, conditions in classifier.label_conditions.items():
                if any(condition.satisfies(assignment) for condition in conditions):
                    probabilities[label] += weight
                    break
    return {label: probability / evidence_weight for label, probability in probabilities.items()}


def _risk(sample, classifier, weighted_keys, evidence_weight):
    posterior = _label_probabilities(sample, classifier, weighted_keys, evidence_weight)
    best = None
    for predicted in classifier.labels:
        risk = sum(probability * Fraction(classifier.costs[true][predicted])
                   for true, probability in posterior.items())
        if best is None or risk < best[1]:
            best = (predicted, risk)
    return best[1]


def brute_force(engine):
    """返回与 InspectionEngine.run 同构的 (费用PMF, 期望损失, P叶, P截停)。"""
    worlds = []
    for sample_id, sample in engine.samples.items():
        names = [attr.name for attr in sample.attributes]
        entries = []
        for values in product(*(attr.values for attr in sample.attributes)):
            assignment = dict(zip(names, values))
            if not _satisfies_evidence(sample, assignment):
                continue
            entries.append((_key(assignment), _assignment_weight(sample, assignment)))
        total = sum((weight for _, weight in entries), Fraction(0))
        if total == 0:
            raise AssertionError(f'样品 {sample_id} 证据无解')
        worlds.append((sample_id, entries, total))

    def terminal_risk(evidence_readings):
        loss = Fraction(0)
        for sample_id, entries, total in worlds:
            sample = engine.samples[sample_id]
            compatible = {}
            for key, weight in entries:
                assignment = dict(key)
                if all(reading.satisfies(assignment) for reading in evidence_readings[sample_id]):
                    compatible[key] = weight
            compatible_mass = sum(compatible.values(), Fraction(0))
            if compatible_mass == 0:
                raise AssertionError(f'样品 {sample_id} 出现零概率证据路径')
            weighted_keys = list(compatible.items())
            loss += _risk(sample, engine.classifiers[sample_id],
                          weighted_keys, compatible_mass)
        return loss

    def solve(node_id, evidence_readings, used, spent):
        node = engine.scheme.nodes[node_id]
        if isinstance(node, LeafNode):
            return {spent: Fraction(1)}, terminal_risk(evidence_readings), Fraction(1), Fraction(0)
        test = engine.tests[node.test_name]
        if spent + test.cost > engine.budget:
            return {spent: Fraction(1)}, terminal_risk(evidence_readings), Fraction(0), Fraction(1)
        assert node.test_name not in used[node.sample_id]
        sample_id = node.sample_id
        entries = next(entries for sid, entries, _ in worlds if sid == sample_id)
        reading_mass = {reading.name: Fraction(0) for reading in test.readings}
        reading_by_name = {reading.name: reading for reading in test.readings}
        compatible_mass = Fraction(0)
        for key, weight in entries:
            assignment = dict(key)
            if not all(reading.satisfies(assignment)
                       for reading in evidence_readings[sample_id]):
                continue
            compatible_mass += weight
            hits = [reading.name for reading in test.readings if reading.satisfies(assignment)]
            assert len(hits) == 1
            reading_mass[hits[0]] += weight
        pmf, expected_loss, p_leaf, p_cutoff = {}, Fraction(0), Fraction(0), Fraction(0)
        for reading_name, mass in reading_mass.items():
            if mass == 0:
                continue
            assert reading_name in node.branches
            probability = mass / compatible_mass
            next_evidence = dict(evidence_readings)
            next_evidence[sample_id] = evidence_readings[sample_id] + (
                reading_by_name[reading_name],)
            next_used = dict(used)
            next_used[sample_id] = used[sample_id] + (node.test_name,)
            child_pmf, child_loss, child_leaf, child_cut = solve(
                node.branches[reading_name], next_evidence, next_used, spent + test.cost)
            for cost, child_mass in child_pmf.items():
                pmf[cost] = pmf.get(cost, Fraction(0)) + probability * child_mass
            expected_loss += probability * child_loss
            p_leaf += probability * child_leaf
            p_cutoff += probability * child_cut
        return pmf, expected_loss, p_leaf, p_cutoff

    initial = {sample_id: () for sample_id in engine.samples}
    initial_used = {sample_id: () for sample_id in engine.samples}
    return solve(engine.scheme.root, initial, initial_used, 0)
