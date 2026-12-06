# Representation Geometry in Language Models

*Undergraduate research project · Qwen2.5-1.5B, with a follow-up in vision*

Language models represent text as vectors in a high-dimensional space. This project asks whether a change in meaning corresponds to a recurring geometric direction, and whether such a direction can be reused in a different context.

**[Read the research notebook](language_reuse_en.ipynb)**

## From language to geometry

Consider two types of comparison:

| Fact | Question | Correct answer |
| --- | --- | --- |
| Alice is taller than Emma. | Who is taller? | Alice |
| Alice is taller than Emma. | Who is shorter? | Emma |
| Diana is older than Marie. | Who is older? | Diana |
| Diana is older than Marie. | Who is younger? | Marie |

Height and age describe different properties, but switching from *taller* to *shorter* and from *older* to *younger* has something in common: both changes reverse which person should be selected without changing the stated fact.

For a language model, changing the question also changes its hidden-state vectors. Subtracting the states for the two questions gives a displacement in hidden space. Averaging these displacements across different names and fact formulations produces an estimated direction.

The **height-derived direction** is estimated from height questions; the **age-derived direction** is estimated in the same way from age questions.

## Testing whether a direction can be reused

If the height direction captures something shared with other comparisons, could it also influence the answer to an age question?

For example, keep the prompt asking *Who is older?* unchanged, but modify its intermediate representation in the direction associated with switching from *taller* to *shorter*. Then let the rest of the model make its prediction. Does Marie become more likely relative to Diana?

The experiments begin by intervening at the final token. The weak effect of this intervention motivates further investigation of the receiving context and of earlier token positions. The subsequent experiments modify four consecutive positions, from the comparative word to the answer colon, after Transformer block 14. The model's weights remain frozen throughout, and test names are held out from direction estimation.

## Does geometric similarity predict functional effect?

On age questions, compare the height-derived and age-derived directions using two measurements:

- **Geometric alignment:** How closely does each direction resemble the actual hidden-state displacement produced by naturally switching the age question? Cosine similarity measures this alignment.
- **Functional effect:** If the model is moved along each direction by the same distance at each token position, how much does its answer preference change?

The second measurement is the increase in log odds of the name answering the opposite question, relative to the other name. A positive value means that the opposite answer gains support; it does not necessarily become the most likely prediction.

![Geometric alignment and functional effect of height- and age-derived directions](figures/language_reuse.png)

**Left:** The age direction is closer to the natural age-question displacement at all four positions. At the comparative word, its mean cosine similarity is 0.904, compared with 0.485 for the height direction.

**Right:** Yet on the same 96 age questions, equal-length intervention along the height directions produces a larger mean change in answer preference (+2.60 versus +2.22).

The crosses represent four length-matched controls formed by reversing part of the fitting data's displacement signs. One reaches +2.90, exceeding both estimated directions. This prevents a stronger claim that the height direction uniquely encodes a shared comparison operation.

**The central observation is that greater geometric similarity does not necessarily imply a greater functional effect.** The model's subsequent computations matter.

The equal-length comparison uses the natural displacement lengths measured from paired test questions. It isolates the choice of direction at those lengths, rather than demonstrating transfer without access to the paired question.

## Reuse depends on context

A separate experiment uses the original fitted height vectors without access to the opposite test states. On age questions with worked examples, the mean gain is +2.464 in the intended direction versus +0.379 for the reverse direction. Removing the worked examples from height questions makes the forward and reverse effects nearly indistinguishable (+0.277 versus +0.254).

This supports conditional reuse of an activation edit, not the existence of a universal semantic axis.

## Does a similar gap appear in vision?

In **ResNet-18**, a clean image gives a reference for repairing its corrupted representation. On the same 1,000 CIFAR-10 test images with colour removed and blur added, one four-dimensional subspace restored **12.0%** of the displacement energy and another **15.6%**. Restoring the smaller component reduced classification cross-entropy more (**0.393 vs 0.228**). For each corruption on its own, the energy and loss rankings agreed. [ResNet experiment and data](archive/vision/representation_adaptation.ipynb)

Those repairs had different lengths. In **DeiT-Tiny**, a second comparison held each image’s total patch-update length fixed. Removing directions to which the breed classifier was sensitive reduced the mean squared change in its centred logits to **0.00362**, compared with **0.02738** after removing equally many random directions. A separate test of trained models showed why stable scores and good predictions deserve separate checks: the unrestricted update improved both segmentation and true-breed cross-entropy over training the segmentation head alone. [DeiT experiment and data](archive/vision/pet_interference.ipynb)

**Can another readout distinguish repairs that give identical class probabilities?** A third experiment kept each image’s four predicted correction coefficients fixed and varied how they were written into ResNet’s pooled representation. The writes differed only in the null space of the centred classification head. On 1,000 held-out grayscale and blurred images, one such write reduced a frozen readout’s mean squared error for the original image’s red–blue balance from **0.014895 to 0.013829**. All ten class probabilities agreed across writes. With blur alone, hidden reconstruction improved again, but the colour readout showed no clear gain. [Null-space experiment and data](archive/vision/reuse_check.ipynb)

Sections 7–9 show the actual image transformations and a pet segmentation example, then recompute the three comparisons from archived arrays on CPU. [English research notebook](language_reuse_en.ipynb)

## Further questions

Cosine similarity describes a geometric relationship between vectors, but does not account for how the model uses them. Could a geometry informed by the model's downstream response better describe functional similarity?

[Park, Choe & Veitch (ICML 2024), *The Linear Representation Hypothesis and the Geometry of Large Language Models*](https://proceedings.mlr.press/v235/park24c.html) offers a theoretical starting point for further investigation.

The language evidence is limited to one frozen model, one layer and controlled English comparison tasks. The visual extension does not test that paper's proposed metric or establish broad task transfer.

## Research materials

[Research notebook](language_reuse_en.ipynb) — Full investigation, figures and results.

[Experimental data](study/language_suffix/) · [Figure code](figures/plot_language_reuse.py) · [Reproduction instructions](REPRODUCING.md)

[Language-only snapshot before the vision extension](https://github.com/edwardwwwy/RepresentationGeo/tree/8cab93b5fd5124ba9adb054c36766b1b076a4fbd) · [Archived V2.0 release](https://github.com/edwardwwwy/RepresentationGeo/releases/tag/language-geometry-v2.0-final)
