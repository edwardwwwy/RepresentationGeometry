# 复现 V2.0 与恢复历史版本

[主 Notebook](language_reuse.ipynb) 使用真实的 Qwen2.5-1.5B 前向记录。打开已执行的文件可以直接阅读。下面两条路径分别从已有激活和从官方权重开始，使用完全相同的试题与评价规则。

## 从发布标签开始

```sh
git clone --branch language-geometry-v2.0.0 https://github.com/edwardwwwy/RepresentationGeo.git RepresentationGeo-language-V2
cd RepresentationGeo-language-V2
git describe --tags --exact-match HEAD
```

该标签对应语言模型 V2.0 的固定快照。当前仓库的默认分支也以这份语言模型研究为正式入口。有访问权限的账户可以克隆私有仓库。

## 路径一：用归档数据运行整本 Notebook

使用 Python 3.13，在仓库根目录运行：

```sh
python -m pip install -r requirements.txt
python -m jupyter lab language_reuse.ipynb
```

选择安装了这些依赖的 Python 内核，第一格代码保留 `rerun_model = False`，再从新内核运行全部单元。此路径只读 `study/`，无需 GPU、Transformers 或模型权重。终端也可以运行整本并保留一份带输出的副本：

```sh
python -m ipykernel install --user --name reprgeo-language --display-name "RepresentationGeo V2"
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=reprgeo-language --output-dir=replay language_reuse.ipynb
```

单独重画首页的年龄题对照图可运行 `python figures/plot_language_reuse.py`。

## 路径二：从冻结模型重跑同一实验

```sh
python -m pip install -r requirements-language.txt
python -m jupyter lab language_reuse.ipynb
```

使用上面的内核，将第一格代码的 `rerun_model` 设为 `True`，从头运行全部单元。三轮数据分别写进 `replay/language_reuse/`、`replay/language_examples/` 和 `replay/language_suffix/`，参考数据保存在 `study/`。不需要训练或微调模型。第一次模型运行会通过 Hugging Face 下载约 3.1 GB 的官方权重；有离线副本时，在启动 Jupyter 前把环境变量 `GEOMETRY_QWEN_DIR` 指向该模型目录。加载器会核对权重、词表与配置的 SHA-256。[官方固定版本](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323) · [加载与校验代码](language_model.py)

参考配置为 Windows、Python 3.13.13、PyTorch 2.12.0+cu130、Transformers 4.57.3、RTX 5070 Ti Laptop GPU、bfloat16、SDPA，批量为 8。需要 GPU 时先安装与驱动兼容的 CUDA 版 PyTorch 2.12 并确认 `torch.cuda.is_available()`。CPU 分支使用 float32；硬件、精度或批量改变时，尤其是接近平局的人名，可能得到不同的分数和首选。使用参考配置重跑后，执行：

```sh
python verify_language_replay.py
```

此命令比较三份 JSON 的完整条目，并对 NPZ 内的每个同名数组逐项检查，允许在相同的占位位置出现 NaN。它核对数值内容，压缩容器自身的写入时间不影响结果。

## 如何定位一条结果

| 研究步骤 | 逐条输入和输出 | 对应实现 |
| --- | --- | --- |
| 两种问法与冒号表征，448 条提示 | [原始数据](study/language_reuse/) | [提示构造](language_prompts.py) · [单位置干预](language_intervention.py) |
| 有无四个解题示例，256 条提示 | [有示例与无示例的同题对照](study/language_examples/) | 同一单位置前向流程，调用 `make_demonstration_rows` |
| 四个位置的写入与跨关系复用，640 条提示（256 条拟合、384 条检验） | [表征、方向与逐题分数](study/language_suffix/) | [分词与位置对齐](language_suffix_prompts.py) · [多位置干预](language_suffix.py) |

`rows.json` 的顺序对应 `scores.npz` 的提示轴；`opposite` 指向同一事实下相反问句的行。读取 `arms` 可以找到各项干预在记录中的位置。`margin` 始终用较大者的人名 logit 减较小者的人名 logit，Notebook 再按提问方向统一正负。第三轮拟合提示只记录自然前向，其他干预在拟合行用 NaN 或 −1 占位。模型直接改问、借真实状态替换、配平逐题步长以及只从拟合集取得的固定写入，在代码中有独立读数。四个错号向量的事后反向检查也保留在归档内。

## V2.0 发布验收

在独立克隆的两个新内核中分别运行了整本 Notebook。在上述参考设备上，归档路径约 3 秒，使用本地官方权重重放同样的三轮约 107 秒（均不含安装和下载）。两条路径都重现了提交中的 9 张表和 3 幅内嵌图；三份 JSON 共 **1,344 条提示记录**，三份 NPZ 共 **57 个数组**，均与归档逐项一致。首页图从归档重画后的 SHA-256 为 `344384858fb8dcc0713171f5f36d412edc1c6b38f4e568da9e79ad5219060f49`。这里的提示记录数包括拟合题与不同条件下的重复目标题。

[GitHub Release](https://github.com/edwardwwwy/RepresentationGeo/releases/tag/language-geometry-v2.0.0) 附带 `RepresentationGeo-language-V2.0.bundle` 与 `SHA256SUMS.txt`。下载并对照 SHA-256 后，可在不访问 GitHub 的情况下恢复发布历史：

```sh
git clone --branch language-geometry-v2.0.0 RepresentationGeo-language-V2.0.bundle RepresentationGeo-language-V2-offline
cd RepresentationGeo-language-V2-offline
git describe --tags --exact-match HEAD
```

这个克隆包含当时跟踪的展示代码、逐题数据、研究分支和历史标签。无需权重即可使用归档路径；要从模型重放，仍需准备已校验的 Qwen 官方权重。

## 恢复 V1.0 阶段

当前项目按两个展示阶段阅读。**V1.0 阶段**是视觉模型与受限适配的前期探索；**V2.0 阶段**是本次正式发布的语言模型研究。Git 中也留有视觉阶段内部使用过的版本号。

| 希望恢复的内容 | Git 引用 |
| --- | --- |
| 最早的实验与模型检查点 | `v0.1.0-research-archive` |
| 视觉项目首次正式封存 | `v1.0.0` |
| 视觉阶段的逐图修复与估计能力检查点 | `v2.0.0`（历史标签） |
| 原视觉复用与 DeiT 双任务研究完成时的仓库布局 | `a9b6efd093494f1df376059f266a31f1260cb336` |
| 本次语言模型正式展示 | **`language-geometry-v2.0.0`** |

在单独克隆中可用 `git switch --detach <标签或提交>` 恢复当时的完整目录结构。发布前已在独立克隆中实际检出这些历史阶段，另外抽查了表征复用提交 `acea8c6`；V1.0 六份参考数据的 SHA-256、旧版离线 Git bundle 及 DeiT 的七本 Notebook 和归档文件均已校验。阅读整理后的视觉材料或运行旧代码，从[视觉目录](archive/vision/README.md)进入。
