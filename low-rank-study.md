# 相同的低秩更新预算，谁得到这一步？

两个模型从相同权重出发，在完全相同的训练图像上，把同一层改动同样大的距离，平均损失也以相同速率下降。**哪一组图像会因此学得更好？**

在 ImageNet 预训练的 ResNet-18 上，我们只转动一个秩 2 适配器的输入子空间。五次数据抽样中，都能在更新前预测哪一侧会给 CIFAR-10 交通工具造成较小损害。两侧车辆交叉熵均高于起点，且车辆准确率平均只相差 0.02 个百分点。这个例子说明为什么要分别测量整体进展、组别损失和下游能力。[公开检查点实验](docs/resnet-probe.md)

**从零学起**　[直接阅读离线教学版](research_notebook.html) · [运行中文研究 Notebook](research_notebook.ipynb)　　**看证明**　[局部几何、全局前沿及反例](docs/geometry.md)

![左侧为可手算的等预算二维例子，右侧为数字及 CIFAR-10 逐种子首步损失差](figures/overview.png)

右侧每个点是一对共享检查点与训练数据的模型。纵轴为负镜像减正镜像的组内测试交叉熵；右侧各图使用自己的纵轴范围。数字图中 CNN 种子 103 是一次预测失败。[从原始结果重绘](experiments/overview_figure.py)

## 一个能实测的几何命题

设 $G$ 是一层权重的联合梯度，$G_m$ 是想追踪的那组图像的梯度。秩为 $r$ 的 LoRA 从零输出、输入因子行正交开始训练。无动量 SGD 的第一次有效权重更新为 $-\eta GP$，其中 $P$ 是一个秩 $r$ 投影。同样大小的联合一阶收益 $\|GP\|_F^2$ 也给出同样的权重位移范数。组别一阶收益 $\langle G_m,GP\rangle_F$ 仍随投影方向变化。以联合梯度的主子空间为轴向两侧旋转，可以把前一个量精确配平，再用独立校准样本预测两侧的组损失排序。

联合最优点附近再多出一个可检验的尺度关系。若截断处有严格谱隙、组别梯度产生非零交叉项，牺牲很小的联合收益 $D$ 时，可达组别收益的全局宽度以 $\sqrt D$ 增长。交叉项为零会消去这一首项；谱隙为零时，零代价也可能对应不同组别回报。独立谱优化在三组矩阵上得到约 0.500 的对数斜率，在最小受测预算差（截断谱隙的百万分之一）处，实验用镜像覆盖各例全局宽度的 15.7% 至 77.7%。上述关系连接了标准的谱扰动与双迹优化。本项目的新意候选是用这种几何做严格的训练干预，检验效应能否跨样本、跨训练阶段、跨任务保留。[推导](docs/geometry.md) · [数值前沿](results/frontier_check.json) · [17 篇近邻原文的对照](docs/related-work.md)

## 从校准等式走到真实模型

交叉熵差取 $L_- - L_+$（单位 nats），正数有利于预先指定的正镜像。只有标记为“实际更新集”的行精确匹配真正第一步的联合一阶收益与有效权重步长。有限步损失仍会受曲率影响。

| 试验 | 预算匹配位置 | 主要观察 |
|---|---|---|
| 手写数字加奇偶提示条，CNN / Transformer | 校准集 | 冲突组首步排序分别为 5/8、8/8。第 40 步平均交叉熵差为 0.00624、0.19596。两架构初始冲突准确率已相差很大。 |
| 同一任务，另加八个新初始化 | 实际更新集 | 秩 2 首步排序为 CNN 7/8、Transformer 8/8，平均差 0.00035、0.00448。每个检查点另测 24 个随机方向，在新 CNN 上联合能量与有符号分数的平均排序相关几乎相同（0.907、0.913）。 |
| CIFAR-10 小 CNN，动物/车辆十分类 | 校准集 | 灰度预训练的五个种子首步均符合预测，车辆平均差 0.05266。改为彩色预训练仍是 5/5，差缩至 0.00737。灰度实验第 100 步有一个种子反转。 |
| ImageNet ResNet-18，CIFAR-10 官方测试 | 实际更新集 | 初始车辆交叉熵 0.43126，正、负镜像分别为 0.43601、0.44033。五次抽样均有相对保护，也均有绝对损害。联合梯度前二方向的加权测试损失最低，车辆损失最高。 |

数字数据按原图划分，所有提示条反事实版本始终同组。数字实验的种子共用同一批测试图；公开 ResNet 的五次抽样也共用一个预训练基座。模型种子和数据抽样不能互换为独立任务数。[数字首次设计](experiments/digits-protocol.md) · [实际预算追加对照](experiments/step_protocol.md) · [CIFAR-10 逐种子记录](docs/cifar-transfer.md) · [ResNet-18 逐抽样记录](docs/resnet-probe.md)

## 已经测到了什么表征变化？

在手写数字上，将不同模型的 48 维隐藏表征冻结，用另外 150 张提示条相符的图像分别拟合线性读出，再测提示条相反的图像。Transformer 正、负镜像的读出准确率是 23.74% 和 22.39%，同一数字交换提示条后的归一化表征位移是 0.737 和 0.820。CNN 的读出差为 0.76 个百分点。两个架构中，直接取联合梯度前二方向的第 40 步平均冲突组交叉熵都比正镜像更低。正镜像是用来隔离学习方向的实验干预，其部署表现要另外比较。[表征测量及基线的实际输出](research_notebook.ipynb)

**换一个真正不同的任务。** 冻结两种数字模型，在 Fashion-MNIST 上从头拟合服装分类读出。官方 10,000 张测试图上，正镜像相对负镜像平均多出的准确率，CNN 为 0.0175 个百分点（4 胜 1 平 3 负），Transformer 为 0.15125 个百分点（6 胜 2 负）。Transformer 正镜像相对联合前二方向仅多 0.0200 个百分点。优化几何对首步组损失的预测更稳定，跨任务表征优势仍弱。[服装任务的完整对照](docs/transfer-probe.md)

## 阅读与复现

世界动作模型的续实验把等预算更新直接施加到 Gemini 的双流 Transformer 上，在同一对更新下比较教师动作、脚本专家动作与配对闭环轨迹。三种骨干的留出检验和失败例子均有逐项记录。[世界动作模型实验与复现](docs/wam-geometry-study.md)

1. **旧问题和旧反例。** 恢复了世界动作模型的原始线性结果与双流实验，并纠正一个谱阈值。旧实验里的弱方向是几乎没有修复；真正的训练后恶化需要在同一检查点前后实测。[旧证据定位](docs/origins.md)
2. **从第一行代码开始。** Notebook 包含图像反事实、自动微分手算检查、两个模型从零训练、逐种子统计和失败例子。读取已执行输出即可学习；Run All 会在 CPU 上复跑两个数字模型，其余表从随附的结果重算。[打开 Notebook](research_notebook.ipynb)
3. **对照已有方法。** LoRA-GA 已研究用梯度选子空间；Fair PCA 的双迹优化已有成熟理论；MARLA 已用低秩激活空间改善难例。第 40 步和新任务上的预测力决定本课题的研究价值。[文献方法与原文定位](docs/related-work.md)

**主项目取舍。** 目前优先保留三角 Flow Matching。表征几何已能解释同等总体进展下哪一组样本会受损。若能进一步在训练前预测哪种内容会保留、哪项独立能力会迁移，这个项目才更有理由升位。这里也给出了以 Mamba 的状态写入和保持来区别两类衰减的实验设计。[两个项目的实证对照与改选条件](docs/research-position.md)

本机实测 Python 3.13.13。以下命令从项目根目录运行，依赖版本见 [requirements.txt](requirements.txt)。数字图像由 scikit-learn 随包提供。已执行的 HTML 包含全部图像、公式与输出，可以离线打开。Notebook 的默认 CPU 复跑不需要下载模型或 CIFAR-10。

~~~sh
python -m pip install -r requirements.txt
python -m jupyter lab research_notebook.ipynb
~~~

完整数字实验写到自选的复跑目录，便于与随附结果逐项核对。

~~~sh
python -m experiments.digits --out replay/digits.json
python -m experiments.step_check --out replay/step_check.json
python -m experiments.frontier_check --output replay/frontier_check.json
python -m experiments.overview_figure
~~~

独立服装读出可用 `python -m experiments.transfer_probe --out replay/transfer_probe.json` 重跑；脚本会获取校验过的官方 Fashion-MNIST 文件，也接受本地数据目录。原实验中用于探针的 64 项数字末步交叉熵与首次记录逐值一致。[数据与探针实现](experiments/transfer_probe.py)

CIFAR-10 实验使用 torchvision 的官方 Python 批次，DATA 指包含 cifar-10-batches-py 的实际目录。已存档的实验在一张 RTX 5070 Ti Laptop GPU 上运行；脚本也提供 CPU 选项。ResNet 首次运行会从 PyTorch 官方来源取得 ImageNet 权重并校验 SHA-256。[CIFAR-10 数据](https://www.cs.toronto.edu/~kriz/cifar.html) · [ResNet 权重与变换](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

~~~sh
python -m experiments.cifar_transfer --data DATA --output replay/cifar_transfer.json
python -m experiments.cifar_transfer --data DATA --source-colour rgb --output replay/cifar_rgb_control.json
python -m experiments.resnet_probe --data DATA --output replay/resnet_probe.json
~~~
