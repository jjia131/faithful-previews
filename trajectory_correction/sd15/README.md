# SD1.5 three-step CFG LoRA

Self-contained SD1.5 package for the checkpoint-compatible Fourier rank-gated CFG architecture (`cfg_gate`). The [trajectory-correction guide](../README.md) covers environment setup and reproduction commands.

- `generate_data.py`: build 60-step teacher endpoint caches from prompt lines.
- `train.py`: train step-specific rank-64 CFG-gated adapters.
- `evaluate.py`: evaluate baseline/raw/EMA.
- `model.py`, `trajectory.py`, `loss.py`, `data.py`, `eval_common.py`: local implementation.
