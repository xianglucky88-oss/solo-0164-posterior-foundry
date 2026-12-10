# solo-0164-posterior-foundry

编译离散概率电路，复用同一份 DAG 处理部分观测、条件推断与参数学习。

使用 Python 3.11.2 与标准库。 在仓库根目录可直接导入 `posteriorfoundry`。

```sh
python3 -B -m posteriorfoundry
```

## 可运行工作流

- `compile`：发布后序、作用域及父引用数
- `likelihood`：计算部分观测的对数概率
- `marginals`：按键恢复变量后验分布
- `flow`：共享叶合并两条父路径的概率质量
- `sample`：抽取与证据一致的完整赋值
- `mode`：返回联合概率最大的合法赋值
- `batch`：流式保留各记录的顺序和分数
- `fit`：保留参数版本与批似然轨迹
- `fit_prior`：使用先验平滑参数后的拟合轨迹
- `invalid_scope`：检测乘积节点跨子树的重叠变量

## 库入口

`compile_circuit(Definition(...))` 编译分类叶、乘积和混合节点。`log_likelihood`、`marginals` 与 `fit` 均接受部分观测。条件样本和有预算的联合查询也可直接调用。

## 轨迹联合训练（各站分段 × 设备轨迹身份）

`posteriorfoundry.trajectory` 在同一份编译电路之上实现整条设备轨迹的联合损失与 Logit 坐标梯度：

- 分段记录可来自扁平列表、`{站号: [记录]}` 分站映射、`StationShard` 或 `{轨迹号: {declared_count, segments}}`；按 `trajectory_id` 汇合，按连续段号与声明段数排序。重复段号抛 `DuplicateSegmentError`、缺段抛 `MissingSegmentError`、声明段数不一致抛 `DeclaredCountMismatchError`，错误均携带轨迹身份；结构合法但无任何相容解释时抛 `TrajectoryImpossibleError`（信息含轨迹号）。
- 每段仍由**同一电路**表达 `P(读数, 离开工况 | 进入工况)`：对每个交接候选坐标用电路条件查询取值（含进入/离开变量证据），相邻段共享同一交接工况；已知工况作为证据固定，缺记工况在链上对全部状态求和。
- 交接链用前向-后向 DP（O(N·S²)，不枚举完整工况序列）；梯度经链后验与电路反向伴随量精确反传，再按每个权重组（分类叶表 / 混合权重 / 初始工况分布）组内正选项的 softmax Logit 坐标换算；概率恰为 0 的结构零没有坐标且恒为零。
- 改变分站划分、轨迹批次或段到达顺序，逐轨迹损失、全批 NLL 与共享梯度保持一致（规范排序 + 按身份对齐 + 可结合累加）。

```python
from posteriorfoundry import (
    compile_circuit, Definition, Variable, Leaf, Product, Mixture,
    assemble_trajectories, CircuitFactorModel, TrajectoryTrainer,
)

dataset = assemble_trajectories({
    'station-a': [{'trajectory_id': 'T1', 'segment_number': 1,
                   'declared_count': 2, 'readings': {'vibration': 'low'},
                   'exit_state': 'running'}],
    'station-b': [{'trajectory_id': 'T1', 'segment_number': 2,
                   'declared_count': 2, 'readings': {'vibration': 'high'}}],
})
model = CircuitFactorModel(
    program, ('stopped', 'running', 'fault'),
    state_variable='exit', entry_variable='entry',
    initial_probabilities=(0.7, 0.3, 0.0))          # 初始 fault 为结构零
result = model.evaluate(dataset)                    # 逐轨迹损失 + 全批 NLL + Logit 梯度
print(result.losses, result.nll, result.gradients)
report = TrajectoryTrainer(model, learning_rate=0.1).fit(dataset, steps=100)
```

离线自检（DP 对显式枚举参考、解析梯度对四阶有限差、分站/批次/顺序一致性、长轨迹、三类报错、梯度下降轨迹）：

```sh
python3 -B -m posteriorfoundry trajectory
python3 -B -m unittest discover -s tests -v
```

命令末尾可加单个工作流名称。构建使用 `python3 -m compileall -q posteriorfoundry`。自动测试留待后续，公开工作流可离线运行。
