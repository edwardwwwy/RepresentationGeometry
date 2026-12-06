# 世界动作模型研究分支

此分支收录 WAM、PAW-JVP 和双流模型在动作任务上的实证。它有单独的问题、评价指标、检查点与复现环境。独立的[表征几何主线](../../README.md)从监督训练和隐藏层特征读出出发。

| 分支材料 | 内容 |
|---|---|
| [原始研究来源与校正](../../docs/origins.md) | 线性弱方向、谱阈值与旧双流结果的来源和适用条件 |
| [实验报告与运行说明](../../docs/wam-geometry-study.md) | 预测误差、动作误差和闭环结果，含失败的条件 |
| [配对更新协议](../../docs/wam-mirror-protocol.md) | 镜像更新的样本、预算与留出评价 |
| [训练脚本](../../experiments/wam_local.py)与[配对干预](../../experiments/wam_mirrors.py) | 沿用原相对路径，可配合已有权重和外部 Gemini 源码复现 |
| [本项目双流输出](../../results/wam_local.json)、[镜像输出](../../results/wam_mirrors.json)、[插柜](../../results/wam_mirrors_reference_cabinet.json)与[交接](../../results/wam_mirrors_reference_handover.json)参考输出 | 逐条件的历史实测记录 |
