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

命令末尾可加单个工作流名称。构建使用 `python3 -m compileall -q posteriorfoundry`。自动测试留待后续，公开工作流可离线运行。
