# 语言模型怎样在隐藏空间中区分两个问题？

## 持续研究探索

**[从主 Notebook 开始：问“谁更高”时，语言模型的隐藏状态发生了什么？](language_reuse.ipynb)**

“Alice 比 Emma 高。”如果我把“谁更高”改成“谁更矮”，输入的最后一个 token 仍是同一个冒号，下一步该说出的人名却换了。我用一个冻结的 Qwen2.5-1.5B 观察这个位置的高维状态，再把从其他姓名估计的方向实际写进去，检查两个名字的相对概率与模型的首选词怎样变化。

第一轮里，换问题能让身高问句的隐藏状态沿相似方向移动，模型却经常照抄第二个名字。这个现象引出了第二轮：在全新姓名的同一道题前给四个答案位置平衡的解题例子。一条事实的正反两问都严格答对，从 6/48 增至 42/48。在有示例的上下文中，写入方向在 11/12 对新姓名上比等长对照更能把分数推向相反的答案；原来严格选对的 90 题中只有 3 题在两个候选人名之间严格改判。去掉示例，同一向量的作用很小。Notebook 从具体句子、真实预测、位移和对照逐步导出这些读数。

第三轮把“写在哪里”和“写哪个方向”分开。在第 14 层，只替换相反问句的真实比较词状态，标准身高题的目标人名分数差增加 5.246，只替换冒号增加 0.277。随后只从八对拟合姓名学出四个位置的固定向量，写进带示例的年龄题，正向与反向分别增加 2.464 和 0.379；同样的写入放在无示例身高题上，两者变为 0.277 和 0.254。一个值得保留的反例是，年龄题自身的平均方向更贴近自然位移，却在逐位置配平长度时产生较小的读出效应。Notebook 同时展示了一个接近身高方向的错号对照和它的反向检查。[四位置实验逐题数据](study/language_suffix/)

**自己运行。** 在仓库根目录打开 `jupyter lab language_reuse.ipynb`，选当前 Python 内核并顺序执行。默认模式读取已归档的模型输出和隐藏向量，只需 Jupyter、NumPy 和 Matplotlib。若要从真实权重重跑，请安装 `python -m pip install -r requirements-language.txt`，将第一格代码的 `rerun_model` 改为 `True`。机器首次运行会下载约 3.1 GB 的固定版本权重；也可以将 `GEOMETRY_QWEN_DIR` 指向同一版本的离线目录。本次模型计算使用 Python 3.13、PyTorch 2.12、CUDA 和 bfloat16，批量 8。CPU 路径使用 float32，速度及分数接近平局时的判定可能不同。[模型与权重版本](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/8faed761d45a263340a0528343f099c05c9a4323/README.md) · [原始问句实验数据](study/language_reuse/) · [四示例对照数据](study/language_examples/)

语言模型主线在独立分支 `codex/language-geometry` 上通过普通 Git 提交持续记录。每轮实验都保留所用提示、逐题结果和可重跑的代码。

## 已有正式展示与前期研究记录

- [V1.0 正式展示](https://github.com/edwardwwwy/RepresentationGeo/tree/v1.0.0) 与[恢复说明](V1.0.md)保留了从 ResNet 入门到表征适配的原始 Notebook、实验数据和复算入口。
- [V2.0 检查点](https://github.com/edwardwwwy/RepresentationGeo/tree/v2.0.0)记录任务敏感方向、有限容量和逐图估计之间的关系。
- [前期视觉探索阅读路径](visual_explorations.md)按问题串联七本原始 Notebook，涵盖 ResNet、表征复用与 DeiT 双任务实验。[完整视觉分支与原 README](https://github.com/edwardwwwy/RepresentationGeo/tree/a9b6efd093494f1df376059f266a31f1260cb336)
- [更早的原始探索](archive/2026-12-research/)包含世界动作模型分支、特征竞争及早期 AG News 梯度更新记录。当前关于比较问句的激活干预有单独的提示、数据与代码。
