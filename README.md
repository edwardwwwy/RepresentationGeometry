# Representation geometry and reuse in a language model

Undergraduate research project · Qwen2.5-1.5B base

Changing *Who is taller?* to *Who is shorter?* leaves the stated fact intact but reverses the answer. **Can the hidden-state change associated with that edit be reused on new questions?** On age questions, age-derived directions matched the natural change in hidden state more closely than height-derived directions did. Yet the height directions had a larger effect on the answer scores.

[English research notebook](language_reuse_en.ipynb) · [Reproduction guide](REPRODUCING.md)

## From a question edit to a prediction

Each fact came with two questions, such as *Who is older?* and *Who is younger?* At each token position studied, the difference between the two hidden states after block 14 of 28 was averaged over eight name pairs. This gave a direction to test on 12 held-out name pairs, balancing name order and question orientation.

With the text and weights fixed, the intervention added or subtracted a fitted vector and let the remaining blocks predict the next token. A positive score means the edit increased the log odds of the name answering the *opposite* question relative to the other name. Editing only the final colon of `Answer:` flipped just 3 of 90 initially correct two-name choices on height prompts with examples. The next test included the comparative word and the three tokens that followed it.

## Geometric alignment and behavioral effect on age questions

![Age directions have higher cosine alignment at all four positions. Height directions produce a larger mean shift in answer log odds. One sign-flipped control exceeds both.](figures/language_reuse.png)

*The left panel shows mean cosine alignment across 48 age facts. The right shows the mean change in log odds across the corresponding 96 questions after editing all four positions together. Each position’s edit length came from the paired question and was the same for all directions.* [Figure code](figures/plot_language_reuse.py) · [Prompt-level data](study/language_suffix/)

The four crosses show controls fitted after reversing the contributions of half the donor name pairs. One control moved the scores further than either fitted direction (+2.895). In a post-hoc check, its sensitivity to reversing the edit was close to that of the height directions. Several orientations could therefore influence this readout.

## Reusing fixed directions across contexts

A separate test fixed both direction and length from the height fitting prompts alone. It applied the same four vectors to every test question and compared the two signs on each prompt.

| Test prompts | Mean log-odds change, intended sign | Same prompts, reversed sign |
| --- | ---: | ---: |
| Height, with four worked examples | +2.682 | +0.799 |
| Same height questions, without examples | +0.277 | +0.254 |
| Age, with four worked examples | +2.464 | +0.379 |

The intended sign had a larger effect on age questions with examples. On height questions, removing the examples nearly erased the difference between signs. Prompt length, format and baseline accuracy changed together, so the comparison does not isolate which feature of the context mattered. Here *reuse* means applying an activation edit during inference. These results cover one layer of one frozen model on controlled English comparisons.

## Reproducing the analysis

The notebooks open with saved outputs. To recompute the analysis on CPU from the archived data, run from the repository root with Python 3.13.

```sh
python -m pip install -r requirements.txt
python -m jupyter lab language_reuse_en.ipynb
```

As a check on the four-position intervention, replacing all four states with their counterparts from the opposite question reproduced its full next-token logits on all 384 held-out prompts. A replay of the three experiments from pinned weights on the reference hardware reproduced all 1,344 prompt records and 57 archived arrays. [Replay and verification](REPRODUCING.md) · [中文研究主线](language_reuse.ipynb) · [中文研究记录](language_research_log_zh.ipynb)

[Archived V2.0 release](https://github.com/edwardwwwy/RepresentationGeo/releases/tag/language-geometry-v2.0-final) · [Earlier vision studies](archive/vision/README.md) · [Research archive](archive/2026-12-research/README.md)
