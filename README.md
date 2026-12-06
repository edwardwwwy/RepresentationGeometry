# Representation Geometry and Reuse in a Language Model

**Undergraduate research project · Qwen2.5-1.5B**

[English Research Notebook](language_reuse_en.ipynb) · [Reproduction Guide](REPRODUCING.md) · [中文研究笔记](language_reuse.ipynb)

## Overview

Language models represent text as high-dimensional vectors. This project explores the relationship between the geometry of these representations and the behaviour of the model: whether directions in hidden space capture shared information, whether they can be reused across contexts, and whether geometric similarity reflects functional similarity.

## Research questions

- Do related changes in a question produce consistent directions in hidden space?
- Can a direction estimated from one set of questions influence predictions on new questions?
- Does geometric alignment predict how strongly a direction affects model behaviour?

## Experimental approach

Consider the statement **Alice is taller than Emma.** Changing *Who is taller?* to *Who is shorter?* reverses the correct answer without altering the stated fact. The resulting change in hidden states provides a simple way to study representation geometry and reuse.

| Stage | Method |
| --- | --- |
| Observe | Extract paired hidden states from the frozen Qwen2.5-1.5B model. |
| Measure | Estimate shared directions and compare them with cosine similarity. |
| Intervene | Add or subtract a direction in hidden space, keeping text and weights fixed. |
| Test reuse | Apply the directions to unseen names, rephrased questions and age comparisons. |

Interventions are performed after Transformer block 14 and evaluated using changes in the relative scores of candidate answers. Matched-length and reversed-sign controls help separate directional effects from general perturbations.

## Key findings

**1. Geometry and function can disagree.** Age-derived directions are more closely aligned with natural changes on age questions, yet height-derived directions produce a larger mean shift in answer scores at matched intervention lengths. One sign-flipped control exceeds both.

![Geometric alignment versus answer-score changes on held-out age questions](figures/language_reuse.png)

*Left: cosine alignment at four token positions. Right: change in candidate-answer log odds under equal-length interventions, averaged over 96 age questions. The paired test question supplies the displacement lengths for this comparison.*

[Figure code](figures/plot_language_reuse.py) · [Prompt-level data](study/language_suffix)

**2. Representation reuse depends on context.** With worked examples, fixed height-derived vectors influence age-question predictions more strongly in the intended direction than in reverse (+2.464 vs +0.379 in mean log-odds change). Without examples, the corresponding difference on height questions nearly disappears.

**Takeaway:** Euclidean cosine alone does not determine the functional effect of an activation direction. Reuse is possible in the studied settings, but it depends on context and intervention position.

## Scope and further research

The evidence covers one frozen model, one intermediate layer and controlled English comparisons. It does not establish a unique semantic axis, broad transfer learning or the full mechanism of natural reasoning.

A natural next question is whether geometry informed by downstream computation can better describe functional relationships between hidden representations. [Park, Choe & Veitch (ICML 2024)](https://proceedings.mlr.press/v235/park24c.html) offers a theoretical starting point for future replication and investigation.

## Research materials and reproducibility

| Material | Contents |
| --- | --- |
| [English research notebook](language_reuse_en.ipynb) | Research questions, methods and results |
| [Chinese research narrative](language_reuse.ipynb) | The progression of the investigation |
| [Chinese technical research log](language_research_log_zh.ipynb) | Implementation, experiment records and numerical checks |
| [Reproduction guide](REPRODUCING.md) | Environment, archived data, model replay and recovery |

All notebooks include executed outputs. To recompute the analysis from archived data on CPU (Python 3.13):

```bash
python -m pip install -r requirements.txt
python -m jupyter lab language_reuse_en.ipynb
```

Full replay from pinned model weights matched 1,344 prompt records and 57 archived arrays on the reference hardware.

[Archived V2.0 release](https://github.com/edwardwwwy/RepresentationGeo/releases/tag/language-geometry-v2.0-final) · [Earlier visual-model investigations](archive/vision/README.md)
