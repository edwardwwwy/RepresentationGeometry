# Representation geometry and reuse in a language model

**V2.0 · An undergraduate research project on Qwen2.5-1.5B**

[Read the English research notebook](language_reuse_en.ipynb) · [中文主 Notebook](language_reuse.ipynb) · [中文研究记录](language_research_log_zh.ipynb)

*Alice is taller than Emma. Who is taller?* Change the question to *Who is shorter?* and the correct answer changes, although the final token, the colon in `Answer:`, stays the same. I started by asking where this change of question goes in hidden space. I then asked a harder question: **if I measure a direction on one set of names and write it into another sentence, will the model actually use it?**

### The experiment

I froze the 28-block base model. At the output of block 14, each token has a 1,536-dimensional residual vector. For each measured position I averaged the paired difference between high-end and low-end questions on eight fitting name pairs. I then added or subtracted that direction on held-out names and let the remaining blocks compute the next token. I measured both **cosine alignment** with natural changes and **change in the log odds of the two candidate names**. Reversing the sign on the same prompt helps distinguish directional use from a perturbation that simply weakens an initially confident answer.

### What changed my interpretation

- **A readable direction can have little influence at a given position.** On 48 held-out height facts, rewriting the question moved the name scores in the expected direction on 44 facts, yet changed the vocabulary-wide top token on only six. In a fresh four-example context, the colon direction beat the mean of four length-matched controls on 11 of 12 name pairs. Writing it flipped the strict two-name choice on only 3 of the 90 initially correct prompts.
- **Reuse depends on where and in what context the update arrives.** I fixed four position-specific height vectors, including their magnitudes, using the fitting prompts alone. On age questions with worked examples, writing them in the intended orientation moved the opposite-answer log odds by **+2.464**, compared with **+0.379** in reverse. On the *same height questions* with and without examples, the forward/reverse values were **+2.682 / +0.799** and **+0.277 / +0.254**, respectively.
- **Fitting the observed geometry and influencing the output gave different rankings.** On age questions, the age-derived directions aligned more closely with the natural changes at all four positions. When writes had the same length at each position of each prompt, the height-derived directions moved the name scores further, **+2.599 vs +2.220**. One sign-flipped control reached **+2.895**. Its sign-sensitive effect in a post-hoc forward/reverse check was close to that of the height directions (**1.089 vs 1.104**, half-differences). The results support conditional reuse; several orientations can influence this readout.

![On held-out age questions, the age directions align better with all four natural shifts, while the height directions produce a larger mean change in name scores. One sign-flipped control is stronger than either.](figures/language_reuse.png)

*Left:* mean cosines over 48 age facts. *Right:* mean log-odds changes over 96 questions. For this particular comparison, the opposite question supplies each position’s true displacement length. The fixed-vector experiment in the second bullet can be run without seeing that opposite question. [Plot source](figures/plot_language_reuse.py) · [Prompt-level data](study/language_suffix/)

Here **reuse** means transporting an activation change at inference time. All weights stayed fixed, and the experiments estimate no gain from fine-tuning on a target task. The cross-relation evidence covers height and age in one model, at one layer, on counterbalanced English prompts. Demonstrations also change sequence length, format and baseline competence. The remaining question is whether a measure that accounts for the downstream computation would explain functional differences better than Euclidean cosine. Park, Choe and Veitch give a theoretical entry point for a later replication. [ICML 2024 paper](https://proceedings.mlr.press/v235/park24c.html)

### Reading and reproduction

| Material | What to look for |
| --- | --- |
| [English research notebook](language_reuse_en.ipynb) | Review the question, definitions, interventions and counterexample with executable figures and results. |
| [中文主 Notebook](language_reuse.ipynb) | Follow the first-person investigation, including the unexpected name-position bias and the decisions it motivated. |
| [中文研究记录 Notebook](language_research_log_zh.ipynb) | Reconstruct the prompts, token alignment, residual writes and checks from the implementation and Git evidence. |
| [Reproduction and recovery](REPRODUCING.md) | Run the saved analyses offline, replay the frozen model, compare every archived array or recover a fixed checkpoint. |

The notebooks open with saved outputs. To recompute the displays from the included records, run from the repository root:

```sh
python -m pip install -r requirements.txt
python -m jupyter lab language_reuse_en.ipynb
```

[**Final V2.0 release**](https://github.com/edwardwwwy/RepresentationGeo/releases/tag/language-geometry-v2.0-final) · [Earlier visual studies and their notebooks](archive/vision/README.md) · [Pre-restructure research archive](archive/2026-12-research/README.md)
