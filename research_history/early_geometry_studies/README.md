# 深度网络训练中的特征竞争与表征几何

当总损失下降时，一个已经学到的特征为什么会在某一层变得更难读出？本项目研究损失函数怎样通过梯度更新改变隐藏层中的特征。我们在同一检查点分叉，用已知输入属性、独立样本上的读出和配对训练区分三件事：任务头怎样使用特征、隐藏层还能读出什么、这些变化能预测多久。

**[无窄瓶颈网络的逐层预测与 32 步留出检验](docs/depth-forecast.md)** · [特征竞争的数学推导与首轮反例](docs/feature-geometry.md) · [最接近的七项工作](docs/feature-geometry-literature.md)

## 已经跑出的结果

| 问题 | 实验及边界 |
|---|---|
| 能否从当前梯度预测哪一层会退化、持续多久？ | 普通与残差网络的三个隐藏层均为 64 维。80 条分支中有 12 条出现持续退化，首步外推只在 1 条上同时判对因子和起始层，二阶预测命中 2 条。扩大读出样本后，四个新种子的恒权实验中首步变化的方向命中率升至 97.9%。[锁定协议、具名失败案例与误差诊断](docs/depth-forecast.md) |
| 总体进步能否掩盖绝对损害？ | 预训练 ResNet-18 的两种配对更新均降低加权 CIFAR-10 测试交叉熵，同时使车辆组交叉熵高于起点。只从损失无法判定具体受影响的特征。[原报告](docs/resnet-probe.md) |
| 总体与组别损失约束了多少表征变化？ | 手写数字 CNN 与 Transformer 上，配平两项损失的一阶改变量和一步权重位移，定向干预后，两种架构各 6/6 个初始化都能预测哪一臂的笔画属性更易读出。在 1% 相对步长下，独立测试的平均两臂差为 0.00271、0.00367 个 $R^2$ 单位。[逐种子结果](results/matched_readout.json) |
| 普通 SGD 会使两种独立特征发生竞争吗？ | 在同一个双因子任务上，分叉后偏重 A 训练 96 步，MLP、CNN 一维瓶颈的 B 测试读出 $R^2$ 都降至约 0.001；四维模型中 B 仍有平均改善。在新的数据和初始化上，窄瓶颈的首步变号权重也可以用分叉前的梯度预测。[全部权重、层与步数](results/feature_competition.json) |
| 改善源任务难例能否推出迁移收益？ | 同一数字 Transformer 更新在种子 22 的冲突组交叉熵上占优 0.18259 nats，冻结表征并重拟合服装分类头后，准确率却低 0.29 个百分点。[同轨迹反例](docs/transfer-probe.md) |

![改变损失权重后，两种模型在窄、宽瓶颈处对特征 B 的测试读出轨迹](figures/feature_competition.png)

图中每条线是八个配对种子的均值，阴影为一个标准误。每个检查点均重新拟合线性读出。[绘图代码](experiments/feature_competition_figure.py)

## 复现

在项目根目录用安装了 [requirements.txt](requirements.txt) 中依赖的 Python 运行。两项新实验均可在 CPU 上复现，数字图像由 scikit-learn 随包提供。

~~~sh
python -m experiments.feature_competition --output replay/feature_competition.json
python -m experiments.matched_readout --out replay/matched_readout.json
python -m experiments.feature_competition_figure --input replay/feature_competition.json --output replay/feature_competition.png
~~~

## 已有研究与分支

- [低秩更新的等预算几何](low-rank-study.md)保留原研究总览、谱前沿推导和各项实验入口。可直接阅读[已执行的教学版](research_notebook.html)或运行[数字实验 Notebook](research_notebook.ipynb)。
- [世界动作模型研究分支](branches/world-action/README.md)单独收录 WAM 与 PAW-JVP 的来源、协议、权重和任务结果。
