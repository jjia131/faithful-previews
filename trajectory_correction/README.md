# Trajectory correction

The `sd15/`, `sdxl/`, and `evaluation/` directories retain the supplied SD training,
teacher-cache generation, reconstruction evaluation, and candidate-ranking code.
The root README provides simpler entry points for a new prompt file.

SD1.5 and SDXL checkpoints share one ZIP download. See the
[download and extraction instructions](../docs/checkpoints.md).

For an existing original-format Teacher60 cache:

```bash
export SD15_BASE_MODEL=stable-diffusion-v1-5/stable-diffusion-v1-5
python trajectory_correction/sd15/evaluate.py \
  --checkpoint checkpoints/sd15.pt --data data/sd15_test_multiseed_k8 \
  --output outputs/sd15_cached --cfg 5 --start 0 --end 4 --gpu 0
```

For SDXL, substitute `sdxl` and set
`SDXL_BASE_MODEL=stabilityai/stable-diffusion-xl-base-1.0`.
Install `requirements-metrics.txt` for the legacy reconstruction evaluators and
`requirements-topk.txt` for their ImageReward scorer. The original cache launchers
assume 100 held-out prompt groups, eight candidates, and CFG 1/3/5/7/9.
The original data generators use a 25,100-line prompt list with fixed split indices.
These restrictions do not apply to the new `experiments.sd` entry point.

The `flux1_dev/` backend preserves the trained FLUX adapter architecture and
sampling arithmetic; its checkpoint-based evaluator is `python -m experiments.flux`.
