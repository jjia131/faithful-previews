# FLUX.1-dev

`backend.py` implements the original four-adapter trajectory architecture,
packed latent convention, and native BF16 reference sampler.

Run `python -m experiments.flux --help` from the repository root. The evaluator
accepts a selected checkpoint through `--checkpoint` and writes previews,
reference images, continuous reconstruction metrics, and a ranking manifest.

## Released checkpoint

Download [flux_lora.pt](https://drive.google.com/file/d/1wM30g-yVTMkTNwhoUQm9oASaM474bG58/view?usp=sharing)
into `checkpoints/`. It contains the four rank-64 trajectory adapters only;
FLUX.1-dev base weights are loaded separately and require access to the model.
Run from the repository root:

```bash
python -m experiments.flux --checkpoint checkpoints/flux_lora.pt \
  --prompts examples/prompts.txt --candidates 8 --output outputs/flux
python -m experiments.ranking --run outputs/flux --metrics pickscore
```

The example prompt file checks the workflow. Use held-out benchmark prompts for
evaluation. See the [root README](../../README.md) for optional baselines and
scoring metrics.
