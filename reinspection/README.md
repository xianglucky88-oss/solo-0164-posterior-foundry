# reinspection — 自适应复检方案核算

对若干质检站的有限自适应复检 DAG 做精确概率核算，输出：

- **总花费逐档概率** `spend_pmf`：每个累计费用档位的发生概率；
- **整批误判损失的期望总和** `expected_misclassification_loss`；
- **预算截停概率** `probability_budget_cutoff` 与**正常到达方案叶概率**
  `probability_leaf`（二者之和恒为 1）。

仅依赖 Python 3.11 标准库。所有内部计算使用 `fractions.Fraction` 精确
有理数，输出同时给出分数字符串与浮点小数值，重切样品、迁移节点后与
独立参考实现的绝对误差不超过 1e-9（分数路径下严格相等）。

## 建模约定

- 每件样品有离散属性词表、若干局部先验因子（因子只声明自己的作用域）
  与初始证据（局部取值条件的合取）。
- 每个测试有正整数费用和有限个读数；读数是若干局部条件的并，
  “满足任一条件即归入该读数”。读数必须对其作用域上的每种联合赋值
  恰好划分一次，缺档或重叠会被定位到样品与测试。
- 方案是有限有向无环图：测试节点指定样品、测试与按读数选择的下一
  节点；叶节点为正常终止。
- 下一次测试开销会使累计花费超出共同预算时，在当前证据下直接截停并
  做贝叶斯最优分类；否则继续，直到方案叶。
- 缺分支或重复测试只在该情形具有正概率且有预算执行时才判为方案错误。
- 推理走变量消除与稀疏因子：不枚举单件样品的全部属性赋值，也不展开
  整批样品的笛卡尔积；测试只约束部分属性时直接使用局部条件。

## 库用法

```python
from reinspection import (Attribute, Condition, Factor, Reading, Sample, Test,
                          LeafNode, Scheme, TestNode, InspectionEngine,
                          Classifier)

sample = Sample(
    's',
    (Attribute('x', ('0', '1')),),
    (Factor(('x',), [(('0',), Fraction(3, 10)), (('1',), Fraction(7, 10))]),),
    (),
)
test = Test('xt', 4, (
    Reading('x0', (Condition({'x': '0'}),)),
    Reading('x1', (Condition({'x': '1'}),)),
))
classifier = Classifier('x', ('0', '1'), None,
                        {'0': {'0': 0, '1': 2}, '1': {'0': 5, '1': 0}})
scheme = Scheme({
    'n0': TestNode('n0', 's', 'xt', {'x0': 'end', 'x1': 'end'}),
    'end': LeafNode('end'),
}, 'n0')
outcome = InspectionEngine(
    (('s', sample),), (('xt', test),), (('s', classifier),), scheme, 10).run()
```

## JSON / 命令行

声明格式见 `tests/sample_problem.json`。

```sh
python3 -B -m reinspection tests/sample_problem.json
python3 -B -m reinspection.example
```

可预期错误（证据无解、读数冲突、方案错误、声明非法）以结构化 JSON
打印到标准错误并以退出码 2 结束，`location` 字段定位到具体样品、
测试或节点。

## 测试

```sh
python3 -I tests/test_reinspection.py   # 22 项单元/边界/不变性测试
python3 -I tests/test_fuzz.py           # 200 个随机问题对独立暴力参考
```

`tests/brute_force.py` 是刻意走不同代码路径（全赋值枚举前向递归）的
独立参考实现，生产代码不依赖它。
