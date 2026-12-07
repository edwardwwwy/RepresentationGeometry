# Representation Geometry in Language and Vision Models

*Undergraduate research project · Qwen2.5-1.5B, ResNet-18 and DeiT-Tiny*

Neural networks represent text and images as high-dimensional vectors. This project explores the geometry of those hidden representations: how changes in an input produce displacements in hidden space, how different directions affect predictions, and how changes in a representation can be reused.

The language and vision experiments combine geometric measurements with controlled interventions on pretrained models. They study directions, subspaces and the relationship between hidden states and model outputs.

**[Read the research notebook →](notebooks/EN_Exploration.ipynb)** · [Portfolio release 1.0](https://github.com/edwardwwwy/RepresentationGeo/releases/tag/portfolio-v1.0.0)

## Language models — directions and reuse

Consider the fact *Alice is taller than Emma.* Changing *Who is taller?* to *Who is shorter?* reverses the correct answer without changing the fact. In Qwen2.5-1.5B, the difference between the hidden states of these two questions gives a direction of change. Averaging that change over several name pairs produces a direction that can be tested on new questions.

Now consider *Diana is older than Marie. Who is older?* The test keeps this question unchanged and writes the height-derived change associated with asking for the lower value into the model's intermediate states. Does Marie gain support relative to Diana? An age-derived direction is estimated in the same way for comparison. The model's weights stay frozen.

![Geometric alignment and functional effect on age comparisons](assets/figures/age_question_interventions.png)

The left panel measures cosine similarity to the hidden-state change caused by naturally switching the age question. The age-derived directions align better at all four positions. The right panel compares edits of matched length: the height-derived directions increase the opposite answer's log odds by **2.60**, versus **2.22** for the age-derived directions. One structured control produces an even larger effect. Higher cosine similarity alone does not predict which edit will be more effective.

In a separate test, the fixed height vectors shift answer preferences on age questions without using any states or displacement lengths from the opposite test prompt. This effect depends strongly on the receiving context. It supports conditional reuse of an activation edit, not a universal semantic direction.

## Vision models — distance, direction and subspaces

### 1. Restoring a representation

![CIFAR-10 image: clean, grayscale, blurred, grayscale plus blur](assets/figures/cifar10_input_views.png)

A clean image and its degraded version have different hidden states. In ResNet-18, restore only the component of that difference within a chosen four-dimensional subspace, then let the rest of the model classify the image.

On 1,000 held-out images with both colour removal and blur, compare the fraction of the squared displacement length restored with the decrease in classification loss:

| Subspace estimated from | Recovered displacement energy | Reduction in classification loss |
| --- | ---: | ---: |
| Colour removal | 12.0% | 0.393 |
| Blur | 15.6% | 0.228 |

Restoring more of the hidden representation does not necessarily benefit the classifier more. This is a diagnostic using paired clean images, not an image recovery method.

### 2. Directional sensitivity

![Pet photograph, annotated foreground mask and saved segmentation predictions](assets/figures/oxford_pet_segmentation.png)

DeiT-Tiny is adapted for pet segmentation while retaining a breed classifier. Removing breed-sensitive directions from learned patch updates, rather than equally many random directions, reduces the mean squared change in centred breed logits from **0.02738 to 0.00362**, even when the total update norm for each image is held fixed.

A separate training comparison shows that making the old scores more stable does not necessarily improve breed recognition.

### 3. Reuse in the classifier's null space

ResNet-18's pooled representation also supports a separately trained readout of the original image's colour balance (mean red minus mean blue pixel intensity). An update in the null space of the centred classification head leaves all ten class probabilities unchanged, but another readout may respond to it.

Changing where the same four predicted correction coefficients are written lowers the colour readout's mean squared error from **0.014895 to 0.013829** on 1,000 grayscale-and-blurred images, without changing the original classification probabilities. With blur alone, the colour readout shows no clear benefit.

The same correction can therefore be organised in hidden space in ways that are more useful to another readout — under the tested condition.

## What these experiments reveal

Distance and angular similarity describe the geometry of changes in hidden states. They do not, by themselves, determine how the model will use a change in that state. Across these experiments, the receiving context, the direction of an intervention and the choice of readout all matter.

The results are limited to the models and tasks studied. They motivate further research into function-aware geometry, informed by [The Linear Representation Hypothesis and the Geometry of Large Language Models (Park, Choe & Veitch, ICML 2024)](https://proceedings.mlr.press/v235/park24c.html).

**[Full research notebook](notebooks/EN_Exploration.ipynb)** · [Reproduction details](docs/reproduction.md)

The notebook contains executed figures and tables, with CPU recomputation from archived experimental data.
