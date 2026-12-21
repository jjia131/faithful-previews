"""Shared utilities for the cached CFG-conditioned few-step experiments."""

from pathlib import Path
from typing import Iterable, Sequence

import torch


# Training uses 4,000 unique prompt/noise groups, while validation and test keep
# the original prompt definitions used by the first CFG experiment.
GROUP_SPLITS = {"train": (0, 4_000), "val": (20_000, 21_000), "test": (21_000, 21_100)}
CFG_VALUES = (1.0, 3.0, 5.0, 7.0, 9.0)


def read_prompts(path: str | Path) -> list[str]:
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        # Preserve physical row indices: the provided 25,100-row file contains a
        # small number of blank prompts, which are valid unconditional examples.
        prompts = [line.rstrip("\r\n") for line in handle]
    if len(prompts) < 25_100:
        raise ValueError(f"Expected at least 25,100 prompt rows, found {len(prompts)}")
    return prompts


def split_indices(split: str) -> range:
    start, end = GROUP_SPLITS[split]
    return range(start, end)


def cfg_label(cfg: float) -> str:
    value = float(cfg)
    return str(int(value)) if value.is_integer() else f"{value:g}"


@torch.no_grad()
def encode_prompt_pair(pipe, prompts: Sequence[str], negative_prompt: str, device):
    """Return conditional and unconditional CLIP hidden states separately."""
    def encode(texts):
        tokens = pipe.tokenizer(
            texts,
            padding="max_length",
            max_length=pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        kwargs = {"input_ids": tokens.input_ids.to(device)}
        if getattr(pipe.text_encoder.config, "use_attention_mask", False):
            kwargs["attention_mask"] = tokens.attention_mask.to(device)
        return pipe.text_encoder(**kwargs)[0]

    cond = encode(list(prompts))
    uncond = encode([negative_prompt] * len(prompts))
    return cond, uncond


def sample_latent(
    unet,
    noise: torch.Tensor,
    cond: torch.Tensor,
    uncond: torch.Tensor,
    cfg,
    steps: int,
    device,
    ddim_steps: Iterable[int] | torch.Tensor | None = None,
    enable_grad: bool = False,
):
    """Sample with SD/DDIM timesteps; ``cfg`` never replaces these timesteps."""
    from DDIM_grad_sample import DDIM_sampling

    if cond.ndim == 2:
        cond = cond.unsqueeze(0)
    if uncond.ndim == 2:
        uncond = uncond.unsqueeze(0)
    text_embeddings = torch.cat([uncond, cond], dim=0).to(device=device, dtype=unet.dtype)
    if isinstance(cfg, torch.Tensor):
        values = cfg.to(device=device, dtype=noise.dtype).flatten()
        if values.numel() == 1:
            cfg = float(values[0])
        elif values.numel() == noise.shape[0]:
            # DDIM's CFG expression broadcasts this over C,H,W.
            cfg = values.view(-1, 1, 1, 1)
        else:
            raise ValueError("CFG must be scalar or have one value per sample")
    ext_steps = None
    if ddim_steps is not None:
        ext_steps = torch.as_tensor(list(ddim_steps), device=device, dtype=torch.long)
        if len(ext_steps) != steps:
            raise ValueError("The number of --fast_ddim_steps must equal --fast_steps")
    return DDIM_sampling(
        x_t=noise,
        model=unet,
        total_steps=1000,
        inference_steps=steps,
        device=device,
        work_on_latent=True,
        text_embeddings=text_embeddings,
        guidance_scale=cfg,
        clip=False,
        scheduler_method="scaled_linear",
        verbose=False,
        enable_grad=enable_grad,
        ext_ddim_steps=ext_steps,
    )[0]


def norm_project(candidate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    target = reference.flatten(1).norm(2, 1, keepdim=True).clamp_min(1e-8)
    current = candidate.flatten(1).norm(2, 1, keepdim=True).clamp_min(1e-8)
    return candidate * (target / current).view(-1, 1, 1, 1)
