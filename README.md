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
- `shared_fit`：同一配方多位置按选项身份共享权重，并对比拆站/换序/空站与集中参考

命令末尾可加单个工作流名称。构建使用 `python3 -m compileall -q posteriorfoundry`。
标准库测试：`python3 -B -m unittest discover -s tests -v`。公开工作流可离线运行。

## 配方身份共享权重

同一份配方的选项比例可能出现在电路的多个混合位置；同名选项在不同位置可以
接到不同子电路，且各位置的槽位顺序可以不同。`Recipe` 用选项身份词表与
位置绑定描述这一结构，训练时把各绑定位置的分支期望计数按身份汇总，每组
只使用一份伪计数做一次归一化，再把同一份共享权重按各位置自己的槽位顺序
映射回发布电路——子节点（原有子电路）始终不变。

```python
from posteriorfoundry import (
    Recipe, OptionBinding, fit_shared, fit_stations, Station, log_likelihood,
)

recipe = Recipe(
    name='taste',
    options=('mild', 'rich', 'smoky'),          # 规范身份顺序，仅用于报告
    bindings=(
        OptionBinding('recipe_a', ('mild', 'rich', 'smoky')),  # 与该 Mixture 子槽对齐
        OptionBinding('recipe_b', ('smoky', 'mild', 'rich')),  # 同一身份，槽位换序
    ),
    pseudocount=0.05,                             # 每组唯一一份平滑设置；None 则沿用训练值
)

# 集中参考：整批证据一次拟合
central = fit_shared(program, records, [recipe], iterations=8, pseudocount=0.0)
central.program          # 最终发布电路：两个位置的同名选项使用同一份权重
central.weights_history  # 每轮 {配方名: (规范顺序共享权重, ...)}
central.history          # 每版整批对数似然和（含初始版）
central.mean_history     # 每版逐样本平均对数似然
# 结果也支持旧 fit 的二元组解包：program, history = central

# 工作端只保留观测明细，上报的只有计数充分统计量
stations = [Station('north', records[:40]), Station('east', records[40:])]
distributed = fit_stations(
    program, stations, [recipe], iterations=8,
    order=['east', 'north'],     # 改变站点到达顺序；也可传下标排列
)
# 某个 Station 的 records 为空即“置空站”，其报告为零计数，合并等价于缺席。
```

对齐保证：站点每轮对同一版发布电路计算本地 E 步统计，协调方用 `fsum` 合并
计数后复用与集中拟合完全相同的轮内核。证据拆分、站点到达顺序变化或某站置空
时，每轮共享权重、最终发布电路参数与整批/逐样本平均对数似然都与集中参考在
浮点末位（约 1e-15，远严于 1e-9）内一致。

配置还支持：

- 紧凑映射：`Recipe('taste', None, {'recipe_a': ('mild','rich','smoky'),
  'recipe_b': ('smoky','mild','rich')}, 0.05)`，或直接把扁平的
  `{位置: (选项身份, ...)}` 传给 `fit_shared`；
- 节点标注：构造 `Mixture(children, weights, recipe='taste',
  options=('mild','rich','smoky'))` 后，`fit`/`fit_shared`/`fit_stations`
  会通过 `recipes_from_definition` 自动派生配方；
- 每组平滑映射：`pseudocount={'taste': 0.1, '*': 0.0}`（`'*'` 为未绑定参数
  的兜底平滑）。

错误约定：配方缺项、同一选项重复、规范词表重复、位置不存在/不是混合节点、
绑定选项数与子节点数不符、同一位置被多个配方或同一配方重复绑定、平滑值非法、
训练证据零质量、站点到达顺序排列不完整等，均抛出 `ValueError`
（配方相关错误为其子类 `RecipeError`）并在消息中给出配方名、位置名与选项名。

观测明细不离开工作端：`Station` 内部持有记录，跨端消息只有
`StationReport`（逐指令期望计数、本地对数似然和、记录数）；也可直接使用
`Station.report(program)`、`merge_reports`/`aggregate_reports` 走消息级协议。
