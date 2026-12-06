# 世界动作模型留下的三个问题

上一轮问，模型从视觉表征预测动作时，如果优化器只能改动几个方向，世界预测误差降低后，动作所需的坐标会怎样？已恢复的材料包括 20 种子线性实验、低秩谱计算和三个后训练种子的双流 Transformer。以下数字来自已有记录的复核。旧实验没有在本轮重新训练。

| 原始观察 | 它对新实验设计的影响 |
|---|---|
| 弱控制方向的冻结读出 NMSE（越小越好）适配前为 0.883890，秩 2、截断动作梯度后为 0.882438，开放动作梯度后为 0.002225。相同秩和截断设置下，把控制目标从弱方向换成强方向，成功率由 3.68% 变为 98.89%。 | 必须从同一检查点记录训练前后变化。未修复、改善较慢、损失绝对上升是三个不同的观察。 |
| 小型双流模型的 Cabinet 任务上，PAW 相对基线的动作漂移由 0.197743 降到 0.162608，闭环成功率均值由 22.29% 到 28.96%（原配对检验 p=0.148）。Handover 分布外成功率从 37.08% 到 32.08%。每个任务共用一套教师和初始学生。 | 用另一个评分函数独立测下游能力，并披露反向种子。代理指标的改善不足以推出闭环收益。原非线性去截断条件还改变了世界损失权重，其差值包含两项干预。 |
| 原报告的 312.8793 是保守上界。在原脚本的分块、正定假设下，设控制协方差为 $C$，$H=C^{1/2}J_c^\top J_c C^{1/2}\succ0$，$b$ 是干扰方差第 $r-d_c+1$ 大值。严格恢复全部控制方向须使 $C+\kappa H\succ bI$。交点是广义最大特征值 $\lambda_{\max}(bI-C,H)$，等号有并列。用五组原始种子矩阵复算得 224.00、271.78、178.65、182.74、145.77。 | 旧问题研究哪些方向进入最优编码。新问题研究哪些样本从一次权重更新中得到改善。两者都要指定谱对象、可选子空间与严格不等式。旧阈值不能直接移植进 SGD。 |

“通道”在旧实验指进入动作的控制相关表征。在新实验中，组平均损失只是观测函数。数字实验另外对同一原图交换标记、比较隐藏向量、重拟合线性读出，以检验组别学习能否联系到表示。

## 来源定位

下列是本机来源的 SHA-256 前 16 位和定位信息，可用于区分旧版本。公开分享本目录时，读者仍可用本目录的代码与公开数据独立运行新实验。

| 来源 | SHA-256 前缀 | 定位 |
|---|---|---|
| [线性实验结果](<C:/Users/edwar/Documents/Codex/2026-12-02/new-chat/outputs/wam_geometry_results.json>) | `7F4E135BABA75B7F` | `summary` 下的 `before_adaptation`、`weak/2/stop`、`weak/2/joint` 与 `strong/2/stop` |
| [理论原始结果](C:/Users/edwar/.gemini/antigravity/scratch/paw_wam_research/results/suite1_theory.json) | `1C276CE96F9CBF4E` | 与 [原矩阵生成程序](C:/Users/edwar/.gemini/antigravity/scratch/paw_wam_research/src/theory_verification.py) 配套 |
| [双流模型原始结果](C:/Users/edwar/.gemini/antigravity/scratch/paw_wam_research/results/suite2_wam_full.json) | `A47EEF1E81D1B7F3` | `tasks.cabinet`、`tasks.handover` |
| [原中文报告](C:/Users/edwar/.gemini/antigravity/scratch/paw_wam_research/REPORT_CN.md) | `29815423252169B1` | 旧假设、解析推导与原消融设计 |
