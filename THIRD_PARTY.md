# External components

This repository uses Diffusers, Transformers, PEFT, and PyTorch through their
public packages. Optional metrics use PickScore, ImageReward, LPIPS, scikit-image,
and PyIQA. Their code and model weights retain their respective licenses.

Pretrained SD, SDXL, FLUX, and unconditional DDPM weights are loaded separately
from their original distributions or from user-supplied local conversions.
Released distilled adapters, when provided, are loaded through the Diffusers
FLUX LoRA interface. No external model weights are redistributed here.
