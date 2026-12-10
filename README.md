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
- `recheck`：按查询身份独立无放回补取场景，交付未抽取集合上的条件概率并报告耗尽
- `mode`：返回联合概率最大的合法赋值
- `batch`：流式保留各记录的顺序和分数
- `fit`：保留参数版本与批似然轨迹
- `fit_prior`：使用先验平滑参数后的拟合轨迹
- `invalid_scope`：检测乘积节点跨子树的重叠变量

## 库入口

`compile_circuit(Definition(...))` 编译分类叶、乘积和混合节点。`log_likelihood`、`marginals` 与 `fit` 均接受部分观测。条件样本和有预算的联合查询也可直接调用。

## 无放回场景补取（质检复核）

`posteriorfoundry.inference.scenarios` 为一批查询提供彼此独立、可分批交错、可保存恢复的无放回场景流：

```python
from posteriorfoundry import compile_circuit, ScenarioRegistry
from posteriorfoundry.example import example

program = example()                       # 同一模型版本的只读编译计划
board = ScenarioRegistry(program, model_version='v1')
board.register('q-42', {'tone': 'bright'}, seed=20261210)  # 查询身份绑定证据与种子

first = board.draw('q-42', 2)             # 每次交付带 query_id、assignment、probability
board.save('recheck-state.json')          # 保存全部查询的 RNG 状态与已交付集合

restored = ScenarioRegistry.load('recheck-state.json', program)
more = restored.draw('q-42', 10)          # 交错补取/恢复后顺序与概率完全一致
```

- 完整赋值是唯一场景；多个混合分支（或共享节点的多条父路径）生成同一赋值时合并为一个场景，其权重由电路前向汇总全部支持路径。
- 每份交付的 `probability` 是该场景在抽中前**尚未交付场景**上的电路条件概率 `W(a) / Σ_{未交付} W`，与穷举预言机的绝对误差不超过 `1e-10`。
- 小/中空间在去重汇总后的场景表上做精确无放回加权选择；组合过大时切换为逐变量残差流式抽取，不预先列出全部赋值，极少见但有正质量的场景不会被误判耗尽。
- 最后一个受支持场景的交付带 `exhausted=True`，再次抽取抛出 `ScenarioExhausted`；查询之间的随机流与已交付集合完全隔离。
- 单查询便捷入口：`draw_scenarios(program, evidence, seed=..., count=...)`、`drain_scenarios(...)`、`ScenarioSession`（别名 `WithoutReplacementSampler`/`ScenarioSampler`）；别名路径 `posteriorfoundry.inference.recheck` 与 `posteriorfoundry.inference.without_replacement`。
- 行为与数值规约测试见 `tests/test_scenarios.py`（`python3 -m unittest discover -s tests`）。

命令行演示：`python3 -B -m posteriorfoundry recheck`（别名 `scenarios`）。

命令末尾可加单个工作流名称。构建使用 `python3 -m compileall -q posteriorfoundry`。自动测试留待后续，公开工作流可离线运行。
