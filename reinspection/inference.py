"""复检方案的概率核算引擎。

引擎在方案 DAG 上做带备忘录的前向递归：每个测试读数的条件概率由变量
消除在当前证据下求出，证据既可以是局部条件的合取，也可以是整段联合
档位（读数指示因子）。预算不足时在当前证据下截停并直接做贝叶斯最优
分类；正常到达方案叶同样按当前后验收件。
"""
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType

from .domain import Condition, Reading, validate_partition
from .errors import EvidenceError, ReadingError, SchemeError
from .factor import Factor, multiply, sum_out, variable_elimination
from .model import validate_label_partition
from .scheme import LeafNode, Scheme, TestNode, validate_dag


@dataclass(frozen=True)
class Outcome:
    """一次递归核算的完整结果。"""
    spend_pmf: MappingProxyType
    expected_loss: Fraction
    p_leaf: Fraction
    p_cutoff: Fraction

    def __post_init__(self):
        object.__setattr__(self, 'spend_pmf', MappingProxyType(dict(self.spend_pmf)))


class SampleInference:
    """单件样品在不断累积证据下的变量消除缓存。"""

    def __init__(self, sample):
        self.sample = sample
        self.domains = sample.domains
        self._indicator_cache = {}
        self._state_cache = {}

    def _piece_indicator(self, piece):
        key = id(piece)
        cached = self._indicator_cache.get(key)
        if cached is not None:
            return cached
        if isinstance(piece, Condition):
            indicator = Factor.indicator(piece, self.domains)
        elif isinstance(piece, Reading):
            scope = tuple(sorted(piece.scope))
            rows = []
            from itertools import product
            for values in product(*(self.domains[name] for name in scope)):
                assignment = dict(zip(scope, values))
                if piece.satisfies(assignment):
                    rows.append((values, Fraction(1)))
            indicator = Factor(scope, rows)
        else:
            raise TypeError(f'未知证据片段类型：{type(piece).__name__}')
        self._indicator_cache[key] = indicator
        return indicator

    def _base_factors(self, state):
        factors = list(self.sample.priors)
        for piece in state:
            factors.append(self._piece_indicator(piece))
        return factors

    def evidence_mass(self, state):
        """当前证据的未归一化联合质量；零质量意味着证据无解。

        用变量消除把全部属性逐个边际化，任何时刻只保留因子的局部
        作用域，绝不构造全属性联合表。
        """
        cache_key = tuple(sorted((type(p).__name__, p.as_tuple()) for p in state))
        if cache_key not in self._state_cache:
            factors = self._base_factors(state)
            names = []
            for factor in factors:
                for name in factor.scope:
                    if name not in names:
                        names.append(name)
            total = Fraction(1)
            for name in names:
                involving = [factor for factor in factors if name in factor.scope]
                if not involving:
                    continue
                factors = [factor for factor in factors if name not in factor.scope]
                joint = involving[0]
                for other in involving[1:]:
                    joint = multiply(joint, other)
                marginal = sum_out(joint, (name,))
                if marginal.scope:
                    factors.append(marginal)
                else:
                    total *= marginal.total()
            for factor in factors:
                total *= factor.total()
            self._state_cache[cache_key] = total
        return self._state_cache[cache_key]

    def posterior(self, state, query_scope):
        """在当前证据下求查询作用域的归一化后验联合因子。"""
        factors = self._base_factors(state)
        joint = variable_elimination(factors, tuple(sorted(query_scope)), self.domains)
        total = joint.total()
        if total == 0:
            raise EvidenceError(
                f'样品 {self.sample.sample_id} 的当前证据没有相容赋值',
                {'sample': self.sample.sample_id})
        return joint.normalized()

    def reading_probabilities(self, state, test):
        """给定当前证据，返回测试各读数的条件概率（含零概率读数）。"""
        posterior = self.posterior(state, test.scope)
        probabilities = {reading.name: Fraction(0) for reading in test.readings}
        reading_by_name = {reading.name: reading for reading in test.readings}
        for key, weight in posterior.rows.items():
            assignment = dict(zip(posterior.scope, key))
            hits = [reading.name for reading in test.readings if reading.satisfies(assignment)]
            if len(hits) != 1:
                raise SchemeError(
                    f'测试 {test.name} 在赋值 {assignment} 上未得到唯一读数',
                    {'sample': self.sample.sample_id, 'test': test.name})
            probabilities[hits[0]] += weight
        total = sum(probabilities.values(), Fraction(0))
        if total != 1:
            raise SchemeError(f'测试 {test.name} 的读数概率之和为 {total}',
                              {'sample': self.sample.sample_id, 'test': test.name})
        return probabilities, reading_by_name

    def classification_risk(self, state, classifier):
        """返回贝叶斯最优判定及其条件期望误判损失。"""
        if classifier.is_attribute_target:
            target = classifier.target
            posterior = self.posterior(state, (target,))
            probabilities = {key[0]: weight for key, weight in posterior.rows.items()}
        else:
            posterior = self.posterior(state, classifier.scope())
            probabilities = {label: Fraction(0) for label in classifier.labels}
            for key, weight in posterior.rows.items():
                assignment = dict(zip(posterior.scope, key))
                matched = [label for label, conditions in classifier.label_conditions.items()
                           if any(condition.satisfies(assignment) for condition in conditions)]
                if len(matched) != 1:
                    raise SchemeError(
                        f'样品 {self.sample.sample_id} 的派生分类在赋值 {assignment} 上不唯一',
                        {'sample': self.sample.sample_id})
                probabilities[matched[0]] += weight
        risks = {}
        for predicted in classifier.labels:
            risk = Fraction(0)
            for true, probability in probabilities.items():
                risk += probability * Fraction(classifier.costs[true][predicted])
            risks[predicted] = risk
        best = min(classifier.labels, key=lambda label: (risks[label], label))
        return best, risks[best], probabilities


class InspectionEngine:
    """绑定样品、测试、分类目标、方案与共同预算的核算器。"""

    def __init__(self, samples, tests, classifiers, scheme, budget):
        self.samples = dict(samples)
        self.tests = dict(tests)
        self.classifiers = dict(classifiers)
        self.scheme: Scheme = scheme
        self.budget = budget if budget is not None else float('inf')
        self._validate_references()
        validate_dag(scheme)
        self.inference = {sample_id: SampleInference(sample)
                          for sample_id, sample in self.samples.items()}
        tests_by_sample = {}
        for node in self.scheme.nodes.values():
            if isinstance(node, TestNode):
                tests_by_sample.setdefault(node.sample_id, set()).add(node.test_name)
        for sample_id, test_names in tests_by_sample.items():
            sample = self.samples[sample_id]
            for test_name in test_names:
                try:
                    validate_partition(self.tests[test_name], sample.attributes)
                except ValueError as exc:
                    raise ReadingError(
                        str(exc), {'sample': sample_id, 'test': test_name}) from None
        for sample_id, sample in self.samples.items():
            if sample_id not in self.classifiers:
                raise SchemeError(f'样品 {sample_id} 缺少分类目标', {'sample': sample_id})
            validate_label_partition(sample, self.classifiers[sample_id])
            mass = self.inference[sample_id].evidence_mass(sample.evidence)
            if mass == 0:
                raise EvidenceError(
                    f'样品 {sample_id} 的初始证据没有相容赋值',
                    {'sample': sample_id})
        self._memo = {}

    def _validate_references(self):
        for node_id, node in self.scheme.nodes.items():
            if isinstance(node, TestNode):
                if node.sample_id not in self.samples:
                    raise SchemeError(
                        f'节点 {node_id} 引用未知样品 {node.sample_id}',
                        {'node': node_id, 'sample': node.sample_id})
                if node.test_name not in self.tests:
                    raise SchemeError(
                        f'节点 {node_id} 引用未知测试 {node.test_name}',
                        {'node': node_id, 'test': node.test_name})
                test = self.tests[node.test_name]
                for reading in node.branches:
                    if reading not in {r.name for r in test.readings}:
                        raise SchemeError(
                            f'节点 {node_id} 声明了测试 {test.name} 不存在的读数 {reading}',
                            {'node': node_id, 'reading': reading})

    def _terminal_loss(self, states):
        loss = Fraction(0)
        decisions = {}
        for sample_id, sample in self.samples.items():
            classifier = self.classifiers[sample_id]
            best, risk, probabilities = self.inference[sample_id].classification_risk(
                states[sample_id], classifier)
            loss += risk
            decisions[sample_id] = {'decision': best, 'expected_loss': risk,
                                    'posterior': probabilities}
        return loss, decisions

    def run(self):
        initial_states = {sample_id: tuple(sample.evidence)
                          for sample_id, sample in self.samples.items()}
        used = {sample_id: () for sample_id in self.samples}
        return self._solve(self.scheme.root, initial_states, used, 0)

    def _solve(self, node_id, states, used, spent):
        state_key = tuple((sid, tuple(piece.as_tuple() for piece in state))
                          for sid, state in sorted(states.items()))
        used_key = tuple((sid, used[sid]) for sid in sorted(used))
        key = (node_id, state_key, used_key, spent)
        if key in self._memo:
            return self._memo[key]
        node = self.scheme.nodes[node_id]
        if isinstance(node, LeafNode):
            loss, _ = self._terminal_loss(states)
            outcome = Outcome({spent: Fraction(1)}, loss, Fraction(1), Fraction(0))
            self._memo[key] = outcome
            return outcome
        test = self.tests[node.test_name]
        if spent + test.cost > self.budget:
            loss, _ = self._terminal_loss(states)
            outcome = Outcome({spent: Fraction(1)}, loss, Fraction(0), Fraction(1))
            self._memo[key] = outcome
            return outcome
        if node.test_name in used[node.sample_id]:
            raise SchemeError(
                f'节点 {node_id} 对样品 {node.sample_id} 重复执行测试 {node.test_name}',
                {'node': node_id, 'sample': node.sample_id, 'test': node.test_name})
        inference = self.inference[node.sample_id]
        probabilities, reading_by_name = inference.reading_probabilities(
            states[node.sample_id], test)
        pmf = {}
        expected_loss = Fraction(0)
        p_leaf = Fraction(0)
        p_cutoff = Fraction(0)
        for reading_name, probability in probabilities.items():
            if probability == 0:
                continue
            target = node.branches.get(reading_name)
            if target is None:
                raise SchemeError(
                    f'节点 {node_id} 缺少正概率读数 {reading_name} 的分支',
                    {'node': node_id, 'sample': node.sample_id,
                     'test': node.test_name, 'reading': reading_name})
            next_states = dict(states)
            next_states[node.sample_id] = states[node.sample_id] + (
                reading_by_name[reading_name],)
            next_used = dict(used)
            next_used[node.sample_id] = used[node.sample_id] + (node.test_name,)
            child = self._solve(target, next_states, next_used, spent + test.cost)
            for cost, mass in child.spend_pmf.items():
                pmf[cost] = pmf.get(cost, Fraction(0)) + probability * mass
            expected_loss += probability * child.expected_loss
            p_leaf += probability * child.p_leaf
            p_cutoff += probability * child.p_cutoff
        outcome = Outcome(pmf, expected_loss, p_leaf, p_cutoff)
        self._memo[key] = outcome
        return outcome
