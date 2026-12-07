# 低秩微调能让语言模型学到什么？

LoRA 冻结基座，在选定权重矩阵旁训练低秩增量。公开结果支持三种能力：改变模型对现有任务的作答方式、学习新的问答配对、提高特定领域的生成表现。它们受基座、数据暴露量、适配层和优化方式共同影响。本页数字来自相应论文，用来定位本项目的组别预测问题。

## 三个可以回查的实验

| 模型与比较对象 | 原作者的结果 | 能回答什么 |
|---|---|---|
| **GPT-3 175B，LoRA 对全量微调。** Hu 等，ICLR 2022，表 4；4.7M 可训练参数的 LoRA 配置。 | MNLI-matched 验证准确率 **91.7% 对 89.5%**；同一参数预算对应的 WikiSQL 逻辑形式验证准确率为 **73.4% 对 73.8%**。 | 两个已定义任务的适配中，极小的可训练参数比例可接近或超过该论文的全量对照。任务、指标和数据域均有明确边界。[原论文，表 4 与附表 15](https://arxiv.org/pdf/2106.09685#page=8) |
| **Guanaco 65B，QLoRA 指令微调。** Dettmers 等，NeurIPS 2023，表 4；冻结 4-bit LLaMA，OASST1 训练。 | Vicuna 对话基准上，GPT-4 评审给出的得分为当时 ChatGPT 的 **99.3%**。交换两模型回答的展示顺序后分别为 **96.7% 和 101.9%**，表列 95% 区间半宽 **4.4 个百分点**。 | 量化冻结基座后仍可显著改变指令对话行为。这里的量是评审给出的**相对分**，受评审和展示顺序影响；表中 ChatGPT 也没有充当同一基座的全量微调对照。[原论文，表 4](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=8) |
| **Llama-2-7B，StarCoder-Python 继续预训练 200 亿 token。** Biderman 等，TMLR 2024，附表 S1、S2。 | HumanEval pass@1（采样温度 0.2）为 **22.4%（LoRA，秩 256）对 26.3%（全量）**；域外三项平均准确率为 **61.7% 对 54.5%**。秩 16 对应 **16.2% 和 63.5%**。 | 在此训练规模下，放宽秩提高了代码任务得分，同时降低了旧任务保留分。域外量是 HellaSwag、ARC-Challenge 和 WinoGrande 的准确率均值；不能据此推断每种能力的保留情况。[LoRA Learns Less and Forgets Less，附录 D](https://arxiv.org/html/2405.09673v2#A4) |

## 新事实、训练数据与秩

*How Much Knowledge Can You Pack into a LoRA Adapter without Harming LLM?*（Findings of NAACL 2025）用基座在若干 few-shot 提示下的作答表现划分“未知”和“已知”。研究在 Llama-3.1-8B-Instruct 的 MLP 上训练秩 1 的 LoRA。表 2 中，500 个原先不会答的 DBpedia 问答、不加额外已知问答时，可靠性得分达到 1.00。可靠性检查回答是否含正确答案或其别名，原问题有意同时出现在训练和评估中。这个设置直接支持新问答配对可被记住；从未见过的事实、反向关系、多跳组合以及预训练时是否见过该事实，都需要各自的测量。论文表 3 还追踪了其他题目的正向与负向变化。[原论文，§3.2–3.4、§4、表 2–3](https://aclanthology.org/2025.findings-naacl.243.pdf#page=5)

Thinking Machines Lab 的原始实验报告 *LoRA Without Regret* 在 Llama 3 和 Qwen3 系列上改变了秩（1–512）、适配模块、批量大小与学习率。在 Tulu3 与 OpenThoughts3 的单轮监督训练中，高秩 LoRA 可以接近全量的损失曲线，低秩配置往往在读入更多数据后才偏离；报告比较的曲线在各步对多个学习率取包络。在其比较中，适配 MLP 很重要，单独提高注意力层的秩不能普遍弥补模块位置差异。因而“足够的秩”应由指定模型、数据量、可训练层和指标下的学习曲线给出；目前没有经普遍验证的“每个事实需要多少秩”的换算。[原始实验报告，Methods and results、LoRA rank、Layers Where LoRA Is Applied](https://thinkingmachines.ai/blog/lora/)

## 有没有人已经做过等预算组别预测？

**最接近的遗忘研究已经用语言模型做过子空间干预。** Jin 的 *What Predicts Forgetting in LoRA Fine-Tuning Across Optimizers*（arXiv:2612.02912v1，2026-12-02）在 Llama-3.2 上学习数学，用通用文本的激活、梯度二阶矩加权适配器增量，检验它能否预测留出优化器的遗忘。在 1B 模型、MetaMath、注意力适配器的实验中，屏蔽 WikiText 激活的主方向，并与相同维数的随机或最小能量方向比较。表 2 与 §5.2 中，移除覆盖 90% 激活能量的主空间时，WikiText 损失增量由 0.112 降至 0.012，实测权重位移范数却由 6.07 升至 6.92。它是近期预印本；给出的主要预测对象是通用文本遗忘。[原论文，§3、§5.2、表 2](https://arxiv.org/html/2612.02912v1)

另有研究在同一训练配方下控制参数量、可训练层和样本暴露，比较不同 PEFT 方法的 GSM8K、代码能力与 FineWiki 遗忘；Ortho-LoRA 则在因子坐标中调整任务梯度，减轻多任务冲突。它们分别覆盖了参数预算比较和组间干预。我们的配对需要满足更具体的条件：同一检查点和实际更新批上，两个等秩投影具有相同的联合损失一阶降幅及有效权重步长；方向在读取测试组前确定；预测对象是未见组样本的有符号损失差。在本次定向检索和上述核查的原文中，没有找到同时满足这些条件的语言模型实验。已有维数匹配与跨优化器预测足以排除“率先发现 LoRA 方向决定遗忘”这一宽泛主张。与该方法对比时，还应把 K-FAC 加权位移列为基线。[受控 PEFT 比较，§4–5，表 2](https://arxiv.org/html/2610.09122) · [Ortho-LoRA，§3.3](https://arxiv.org/html/2601.09684v1) · [本项目更广的文献审查](related-work.md)

**检索范围。** 截至 2026-12-06，在原论文、会议论文集及作者的技术报告上核对了上述设置。针对先例另检索了 `LoRA subgroup gradient matched norm`、`equal aggregate gradient energy low-rank projection`、`subspace intervention matched dimension forgetting` 等近义概念。该结论限定于所查材料；直接复现这些语言模型基准并非本次文献核查的一部分。
