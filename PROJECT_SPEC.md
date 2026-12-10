# Product specification

编译离散概率电路，复用同一份 DAG 处理部分观测、条件推断与参数学习。

## Operation

- 编译时校验拓扑、概率表和作用域。
- 零质量以负无穷表示，条件查询拒绝零质量证据。
- 共享节点汇总所有父路径的质量，参数更新创建独立快照。

## Responsibility map

- `posteriorfoundry/domain.py` — 定义变量及状态词表。
- `posteriorfoundry/node.py` — 区分分类叶、互斥作用域乘积与混合节点。
- `posteriorfoundry/definition.py` — 捕获拥有独立参数生命期的电路定义。
- `posteriorfoundry/ordering.py` — 生成稳定的后序并检查引用与环。
- `posteriorfoundry/scope.py` — 验证乘积分解性、加权和的作用域一致性与根变量覆盖。
- `posteriorfoundry/probability.py` — 校验输入概率表并归一化学习后的计数。
- `posteriorfoundry/instructions.py` — 承载已编码的叶与内部算子。
- `posteriorfoundry/lower.py` — 编译节点名、子指令索引与概率对数。
- `posteriorfoundry/program.py` — 保存一次编译得到的只读执行计划。
- `posteriorfoundry/compile.py` — 将逻辑定义转换为可安全复用的推断计划。
- `posteriorfoundry/logmath.py` — 处理零质量及极小非零质量的对数运算。
- `posteriorfoundry/inference/evidence.py` — 将部分观测编码为变量状态坐标。
- `posteriorfoundry/inference/forward.py` — 以前向指令流计算每个子电路的证据似然。
- `posteriorfoundry/inference/condition.py` — 拒绝零质量条件并保留一次完整的前向结果。
- `posteriorfoundry/inference/branches.py` — 计算条件证据下每个混合分支的责任概率。
- `posteriorfoundry/inference/flow.py` — 合并共享节点来自全部父路径的期望质量。
- `posteriorfoundry/inference/leaf_states.py` — 从叶参数及观测还原条件状态分布。
- `posteriorfoundry/inference/posterior.py` — 收集变量的后验边缘分布。
- `posteriorfoundry/inference/likelihood.py` — 提供可以表示零概率的对数似然查询。
- `posteriorfoundry/inference/choice.py` — 以正质量候选执行概率抽样。
- `posteriorfoundry/inference/sampling.py` — 沿着与观测相容的分支采样完整状态。
- `posteriorfoundry/learning/counts.py` — 存储并累加每条观测提供的叶和分支统计量。
- `posteriorfoundry/learning/reestimate.py` — 从期望计数发布新参数并重建对应指令表。
- `posteriorfoundry/learning/fit.py` — 迭代更新模型并记录每个版本的批量似然。
- `posteriorfoundry/inference/enumerate.py` — 在显式状态空间预算内搜索联合最可能赋值。
- `posteriorfoundry/inspect.py` — 暴露编译布局与共享节点的父引用数。
- `posteriorfoundry/inference/batch.py` — 提供保留输入行序的流式似然查询。
- `posteriorfoundry/example.py` — 生成具有共享叶及部分观测的离线示例。
- `posteriorfoundry/inference/trace.py` — 定义一次条件推断保留的证据和数值记录。
- `posteriorfoundry/vtree.py` — 定义二叉属性树并校验乘积节点的树契约。
- `posteriorfoundry/inference/exact.py` — 提取冻结权重的精确有理数电路与边缘化视图。
- `posteriorfoundry/inference/contraction.py` — 在属性树上做多副本张量收缩而不展开联合表。
- `posteriorfoundry/inference/dependence.py` — 交付条件联合后验与边缘乘积的平方欧氏距离。
- `posteriorfoundry/inference/stations.py` — 按样品与观测版本合并多站证据并分流冲突与零质量。
- `posteriorfoundry/inference/dependence_batch.py` — 串联合并、分流与批量联合依赖查询。
- `posteriorfoundry/dependence_example.py` — 生成满足树契约的联合依赖示例电路。
- `posteriorfoundry/__init__.py` — 集中暴露面向调用者的定义及查询入口。
- `posteriorfoundry/__main__.py` — 以标准输入样例展示各阶段输出。

## Runtime

Python 3.11.2, no external dependencies. The example module executes the library and emits observable workflow results.

## 工作流结果

- `compile`：发布后序、作用域及父引用数。子图不可达或引用循环即拒绝。
- `likelihood`：计算部分观测的对数概率。未知观测变量被拒绝。
- `marginals`：按键恢复变量后验分布。零质量证据不能条件化。
- `flow`：共享叶合并两条父路径的概率质量。重复或遗漏一条父路径会破坏后验。
- `sample`：抽取与证据一致的完整赋值。不存在相容赋值时拒绝。
- `mode`：返回联合概率最大的合法赋值。状态空间超预算时拒绝。
- `batch`：流式保留各记录的顺序和分数。非法观测时给出错误。
- `fit`：保留参数版本与批似然轨迹。训练观测不可能时拒绝更新。
- `fit_prior`：使用先验平滑参数后的拟合轨迹。非有限先验权重被拒绝。
- `invalid_scope`：检测乘积节点跨子树的重叠变量。非法作用域不能编译。
- `dependence`：在二叉属性树上交付两组属性条件联合后验与边缘乘积的平方欧氏距离，多站证据按样品与版本合并，冲突与零质量分别分流。

公开工作流使用离线样例。测试套件延期。
