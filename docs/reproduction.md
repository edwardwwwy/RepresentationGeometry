# Reproducing the language and vision experiments

Start with the [English research notebook](../notebooks/EN_Exploration.ipynb). The [Chinese research notebook](../notebooks/CN_Exploration.ipynb) follows the questions and findings, and the [Chinese experiment log](../notebooks/CN_Experiment_Log.ipynb) records the implementation and numerical checks. All three use the same saved experiments.

To reproduce the [official 1.0 portfolio](https://github.com/edwardwwwy/RepresentationGeo/releases/tag/v1.0.0), clone the tagged snapshot and run the commands below from its root. The vision sections use the [archived per-image arrays](../research_history/vision_models/study/) and [shared NumPy code](../src/vision_readout.py).

```sh
git clone --branch v1.0.0 https://github.com/edwardwwwy/RepresentationGeo.git
cd RepresentationGeo
```

## Read and execute offline

Using Python 3.13, install `requirements.txt` and open any of the three notebooks in JupyterLab. The default cells read the committed JSON and NPZ files. They require no model download or GPU. For a noninteractive run from the repository root:

```sh
python -m pip install -r requirements.txt
python -m ipykernel install --user --name reprgeo-language --display-name "Representation Geometry"
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=reprgeo-language --output-dir=local_runs/notebooks notebooks/EN_Exploration.ipynb "notebooks/CN_Exploration.ipynb" "notebooks/CN_Experiment_Log.ipynb"
```

Nbconvert writes executed copies under `local_runs/notebooks/`. Rebuild the README figure with `python src/plot_age_interventions.py`.

To regenerate the two example PNGs from the source images and archived masks, use the [original vision environment](../research_history/vision_models/requirements.txt) and run `python src/plot_vision_examples.py --data-root <torchvision-data-directory>` from the repository root. Add `--download` to populate a fresh data directory. [Sample selection and plotting code](../src/plot_vision_examples.py)

## Replay from pretrained weights

1. Install `python -m pip install -r requirements-language.txt` into the same environment. For a GPU replay, use a CUDA build of PyTorch compatible with the device.
2. Open [the Chinese main notebook](../notebooks/CN_Exploration.ipynb) in that environment. In its first code cell set `rerun_model = True` and run all cells from a new kernel. This runs the three published experiments, preserves the reference data in `experiment_results/qwen/` and writes predictions to the corresponding directories in `local_runs/qwen/`.
3. Run `python src/verify_language_replay.py` from the root. It checks the complete row records and every NPZ field, including shape, dtype and NaNs in matching unused fit slots. It checks the arrays themselves, independent of zip metadata.

For a shorter hands-on check on the reference GPU, set `check_live_batch = True` in section 3 of the Chinese research log. It follows the first eight prompts through the tokenizer, the block-14 hook and the candidate logits, and compares the computed values with the reference batch. Section 8 of the log also exposes the three full replay calls and verifier in one cell.

The loader obtains about 3.1 GB of public Qwen weights and tokenizer files on first use. For an offline full replay, set `GEOMETRY_QWEN_DIR` to the pinned model directory *before* starting Jupyter. The loader checks seven file hashes. Reference setup: Windows, Python 3.13.13, PyTorch 2.12.0+cu130, Transformers 4.57.3, RTX 5070 Ti Laptop, bfloat16, SDPA and batches of eight. CPU execution uses float32. Exact reproducibility across other devices, precisions or batch sizes can differ, especially for tied candidate scores. [Pinned model revision](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323) · [Weight and tokenizer checks](../src/language_model.py)

## Data and code map

| Stage | Inputs and raw outputs | Implementation |
| --- | --- | --- |
| Single-position question contrast | [448 prompts](../experiment_results/qwen/single_position/) | [Prompt generation](../src/language_prompts.py), [block-14 residual capture and intervention](../src/language_intervention.py) |
| Matched prompts with and without four demonstrations | [256 prompts](../experiment_results/qwen/worked_examples/) | Same forward pass with `make_demonstration_rows` |
| Four-position transport across contexts | [640 prompts](../experiment_results/qwen/four_position_edits/), including 256 fit and 384 held out | [Token alignment](../src/language_suffix_prompts.py), [intervention arms and checks](../src/language_suffix.py) |

The `rows.json` order is the prompt axis. In `scores.npz`, `opposite` indexes the opposite question on the same fact. The stored `margin` is the higher-end person's logit minus the lower-end person's logit. [Shared readout code](../src/language_readout.py) orients each edit towards the answer to the opposite question. The complete record includes fit prompts, explicit controls, ties and negative results. In stage three only clean states/scores were recorded on fitting rows; other arms have NaN or −1 placeholders there. The reversed sign-flip controls in the age discussion were a post-hoc check. Sources for the pre-outcome decisions are linked in the notebooks.

## Historical verification of the language-only V2.0 checkpoint

The [portfolio content commit](https://github.com/edwardwwwy/RepresentationGeo/commit/73518d7d4a1f67b55d9e2a2fc7967263819bf117) was checked in a fresh clone.

| Check | Result on the reference setup |
| --- | --- |
| Notebook execution from committed data | Three new kernels ran all 34 code cells with model downloads disabled. All 39 outputs matched the saved text, tables and figures, including 16 rendered tables and four PNG plots. The fixed-vector table in each language also matched a separate calculation from the prompt-level margins. |
| Minimal installation | A clean Python 3.13.13 virtual environment installed only `requirements.txt` and passed `pip check`. Notebook execution at that commit reproduced all text, tables and figure pixels without PyTorch or Transformers installed. |
| Model replay | Starting with the pinned weights, the Chinese main notebook reproduced 448, 256 and 640 prompt records and all 18, 18 and 21 array fields, respectively. Exact agreement covers the stored hidden states, intervention scores, control directions and unused fit slots. |
| Technical log and cover figure | The log’s optional eight-prompt check matched the saved block-14 states and candidate margins. Rebuilding the README figure reproduced its SHA-256, `344384858fb8dcc0713171f5f36d412edc1c6b38f4e568da9e79ad5219060f49`. |
| History and data | A separate clone restored from a self-contained Git bundle passed `git fsck --full --strict`. The four pre-existing annotated tags resolved to their original objects and commits. The seven visual notebooks matched their original Git blobs. |

## Earlier research checkpoints

The [final V2.0 release](https://github.com/edwardwwwy/RepresentationGeo/releases/tag/language-geometry-v2.0-final) includes a Git bundle and `SHA256SUMS.txt`. Compare the downloaded bundle with the listed SHA-256, then recover it without contacting GitHub:

```sh
git clone --branch language-geometry-v2.0-final RepresentationGeo-V2.0-final.bundle RepresentationGeo-V2-offline
cd RepresentationGeo-V2-offline
git describe --tags --exact-match HEAD
```

The bundle includes the tracked data, code, reachable history, branches present at sealing, and earlier tags. The unmodified official model weights are obtained separately for a model replay.

| Snapshot | Git ref |
| --- | --- |
| Archived bilingual language-only portfolio | `language-geometry-v2.0-final` |
| Earlier Qwen V2.0 checkpoint and its original Chinese materials | [`language-geometry-v2.0.0`](https://github.com/edwardwwwy/RepresentationGeo/tree/language-geometry-v2.0.0) |
| Visual studies, including the original complete DeiT layout | `a9b6efd093494f1df376059f266a31f1260cb336` |
| Early visual geometry study | [`vision-v1.0.0`](https://github.com/edwardwwwy/RepresentationGeo/tree/vision-v1.0.0) |
| Later visual checkpoint and earlier exploratory archive | `v2.0.0`, `v0.1.0-research-archive` |

If an older local clone still resolves `v1.0.0` to the visual study, refresh that tag with `git fetch origin +refs/tags/v1.0.0:refs/tags/v1.0.0`.
