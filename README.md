# Faithful Few-Step Previews

Research code for **[Unlocking Few-Step Diffusion for Faithful Previews](https://arxiv.org/abs/2609.34406)**.
Evaluate oracle noise optimization, learned input correction, trajectory
correction, and preview-based candidate selection using supplied checkpoints.

![Input and trajectory correction for few-step previews](docs/method.png)


## Setup

Use Python 3.10+ and a CUDA GPU for full-size models. Install a compatible PyTorch
build, then:

```bash
pip install -r requirements.txt
```

Checkpoints and base-model weights are not bundled. Download the trained weights
below and save them under `checkpoints/` with the listed filenames.

| Checkpoint | Download | Save as |
|---|---|---|
| CelebA-HQ input corrector | [Google Drive](https://drive.google.com/file/d/1lmEx0RqtAreix8_wz4s3cf5M5yqc9sDI/view?usp=sharing) | `checkpoints/celeba.pt` |
| Bedroom-to-CelebA input corrector | [Google Drive](https://drive.google.com/file/d/1GcJuc-20WUACjLDmFCVDd2wi8fqsvW4i/view?usp=sharing) | `checkpoints/bedroom_to_celeba.pt` |
| SD1.5 / SDXL trajectory checkpoints | [Google Drive (ZIP)](https://drive.google.com/file/d/1QDKXkrI-2NHchdB5wwru15_4-m5jC49g/view) | Extract; see instructions below |
| FLUX.1-dev trajectory LoRA | [Google Drive](https://drive.google.com/file/d/1wM30g-yVTMkTNwhoUQm9oASaM474bG58/view?usp=sharing) | `checkpoints/flux_lora.pt` |

SD1.5 and SDXL checkpoints are distributed together in `ckpt_sd15_sdxl.zip`.
Extract the archive and place the corresponding checkpoint files at
`checkpoints/sd15.pt` and `checkpoints/sdxl.pt` for the examples below, or pass
their extracted paths directly with `--checkpoint`.

Base models accept local paths or Hub IDs. FLUX.1-dev requires access to its base
weights. See [checkpoint formats](docs/checkpoints.md). All commands below run
from this directory.

## Main experiments

**1. Oracle noise optimization.** Optimize only the noise of a frozen three-step sampler.

```bash
python -m experiments.noise --experiment oracle --dataset church \
  --model google/ddpm-ema-church-256 --count 100 --updates 200 --lr 0.03 \
  --output outputs/oracle_church
```

Also supports `celebahq` and `bedroom` with the matching `--model`.

**2. Input correction and transfer across step counts.** Evaluate a trained
corrector against raw DDIM and DPM++ without training any baseline.

```bash
python -m experiments.noise --experiment input --dataset celebahq \
  --model google/ddpm-ema-celebahq-256 --checkpoint checkpoints/celeba.pt \
  --steps 3 4 6 8 --rescale-exponent 2 --output outputs/input_celeba
```

Use `--steps 3` for the main input-correction comparison. Add `--perceptual`
after installing `requirements-metrics.txt` for LPIPS and SSIM.
For Bedroom-to-CelebA transfer, keep the CelebA base model and use
`--checkpoint checkpoints/bedroom_to_celeba.pt --corrector resunet`.

**3. SD1.5 / SDXL trajectory fidelity and previews.** Supply one prompt per line.
The small example file checks the workflow; use held-out benchmark prompts for evaluation.

```bash
python -m experiments.sd --family sd15 --checkpoint checkpoints/sd15.pt \
  --prompts examples/prompts.txt --cfg 5 --candidates 8 --output outputs/sd15
python -m experiments.sd --family sdxl --checkpoint checkpoints/sdxl.pt \
  --prompts examples/prompts.txt --cfg 5 --candidates 8 --output outputs/sdxl
```

These evaluate corrected and raw DDIM previews against 60-step references.
Use `--model` for a local base model, `--weights raw` to select non-EMA weights,
and separate runs with `--cfg 1`, `3`, `5`, or `7` for the guidance comparison.
For the original saved-cache evaluation, see [the included SD code](trajectory_correction/README.md).

**4. FLUX.1-dev previews and selection.** Generate four-step previews and paired
28-step references with a selected trajectory checkpoint.

```bash
python -m experiments.flux --checkpoint checkpoints/flux_lora.pt \
  --prompts examples/prompts.txt --candidates 8 --output outputs/flux
```

The baseline is raw four-step Euler. Optionally add
`--distilled-lora PATH --distilled-weight-name FILE.safetensors` to load released
FLUX LoRA weights, such as TDD, without retraining. Omit the weight name for a
single local file; set `--distilled-guidance` to the released model's setting.

**Rank candidate pools.** The same scorer works on any SD or FLUX output above.

```bash
python -m experiments.ranking --run outputs/flux --metrics pickscore
# Optional second metric:
pip install -r requirements-topk.txt
python -m experiments.ranking --run outputs/flux --metrics pickscore imagereward \
  --output outputs/flux/ranking_both
```

The report includes Spearman correlation, selected **teacher** score, regret,
random-selection score, and the full best-of-K oracle. A selected preview identifies
the original noise to render with the full-step model. At K=8, FLUX screening plus
one final render costs 60 denoiser evaluations, versus 224 for full best-of-eight.
Offline evaluation generates all reference images to measure ranking and regret.

Runs write `config.json`, `per_image.csv`, `summary.json`, and example images.
SD/FLUX also write `manifest.json`; ranking adds per-candidate and per-prompt CSVs.
Use a new output directory for each run. Smaller `--count`, `--limit`, or
`--candidates` values are useful for checking an installation.

## Scope and checks

This release covers the main experimental workflow, not every table entry or
appendix ablation. LD3/ConSolver retraining, probe training, and agent-based scoring
are not required. [Protocol notes](docs/experiments.md) describe the coverage and
numerical conventions. CPU checks (no downloads):

```bash
python -m unittest discover -s tests -v
```

Full-size checkpoint evaluation requires the supplied weights, matching prompts,
and a GPU; it was not rerun as part of this packaging pass.
