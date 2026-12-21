# Checkpoints

Download the released weights from the [root README](../README.md#setup) into
`checkpoints/`. The CelebA and Bedroom-to-CelebA files contain only the learned
input corrector; `flux_lora.pt` contains only the selected trajectory adapters.
These three files retain the original tensor precision and omit base-model weights,
optimizer state, and training metadata. The download sizes are approximately
144 MB, 130 MB, and 1.67 GB, respectively.

SD1.5 and SDXL checkpoints are bundled together in
[`ckpt_sd15_sdxl.zip`](https://drive.google.com/file/d/1QDKXkrI-2NHchdB5wwru15_4-m5jC49g/view).
Extract the archive, then place the SD1.5 checkpoint at `checkpoints/sd15.pt`
and the SDXL checkpoint at `checkpoints/sdxl.pt` to use the documented commands.
Alternatively, keep the extracted filenames and pass each model's checkpoint
path directly with `--checkpoint`.

Load trusted PyTorch checkpoints only: the original input and SD formats include
Python metadata and are loaded with `weights_only=False`.

| Experiment | Expected format | Architecture |
|---|---|---|
| Church input correction | `{'model': state_dict, ...}` | ResUNet, base 64, depth 4 |
| CelebA-HQ input correction | `{'model': state_dict, ...}` | ResUNetAttn, base 64, depth 4, attention levels 2/3 |
| Bedroom-to-CelebA input correction | `{'model': state_dict, ...}` | ResUNet, base 64, depth 4; apply to the CelebA sampler |
| SD1.5 / SDXL | `{'student': state_dict, 'ema': state_dict, 'args': dict, 'update': int}` | Original custom CFG-gated trajectory adapters |
| FLUX.1-dev | `{'state': state_dict, ...}` | Four PEFT adapters named `step_0` ... `step_3`, rank 64 |
| Released FLUX distilled LoRA | Diffusers `.safetensors` / LoRA directory | Imported through the FLUX LoRA loader |

SD `args` must contain `rank`, `alpha`, `adapter_count`, and `timesteps`.
The default sampler has three adapters and timesteps `[666,333,0]`.
Its custom adapter state is not interchangeable with a generic PEFT LoRA file.
Use `--weights ema` (default) or `--weights raw` to choose the trained state.
`--model` overrides old machine-specific model paths in checkpoint metadata.

For FLUX, the original selected `best.pt` already stores the chosen raw/EMA
weights under `state`. Resume checkpoints with optimizer state are rejected so
the evaluator cannot silently substitute unselected training weights. Use
`--rank` only if the checkpoint was trained with a different rank. The original
checkpoint's `config.protocol.rank` is checked when present; all parameter names
and shapes must match. The selected state uses names such as
`net.transformer_blocks.0.attn.to_q.lora_A.step_0.weight`.

For a minimal anonymous checkpoint export, keep only the required tensors and
architecture metadata. For example, an existing FLUX `best.pt` can be reduced to
`{'state': saved['state']}`. For SD, retain the four top-level keys above, remove
machine-specific paths from `args`, and retain the public base-model identity,
sampling grid, and scheduler provenance. Do not publish resume files containing
training paths or optimizer history.

Pixel base models are loaded with `UNet2DModel.from_pretrained`, whereas SD and
FLUX expect a Diffusers pipeline directory or Hub ID. The LSUN and CelebA-HQ
models use `google/ddpm-ema-church-256`,
`google/ddpm-ema-bedroom-256`, and `google/ddpm-ema-celebahq-256`.

For input correctors, `--corrector` overrides the dataset's default architecture.
Load `celeba.pt` with `--dataset celebahq`; load `bedroom_to_celeba.pt` with
`--dataset celebahq --corrector resunet`. Both use the CelebA-HQ base model at
evaluation. The transferred corrector was trained through a Bedroom backbone
using CelebA teacher targets. Base-model weights are loaded separately.
