"""One explicit DDIM numerical contract shared by SDXL cache and training."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from diffusers import DDIMScheduler, EulerDiscreteScheduler


def build_ddim_contract(base_model: str | Path, inference_steps: int,
                        device: torch.device | str = "cpu",
                        local_files_only: bool = True,
                        revision: str | None = None):
    """Derive DDIM coefficients from the base model's immutable scheduler config."""
    native = EulerDiscreteScheduler.from_pretrained(
        str(base_model), subfolder="scheduler", local_files_only=local_files_only,
        revision=revision,
    )
    config = native.config
    required = {
        "num_train_timesteps": 1000,
        "beta_schedule": "scaled_linear",
        "prediction_type": "epsilon",
    }
    wrong = {key: (getattr(config, key, None), expected)
             for key, expected in required.items()
             if getattr(config, key, None) != expected}
    if wrong:
        raise ValueError(f"Unsupported SDXL scheduler contract: {wrong}")
    ddim = DDIMScheduler.from_config(config)
    ddim.set_timesteps(int(inference_steps), device=device)
    alphas = ddim.alphas_cumprod.to(device=device, dtype=torch.float32).contiguous()
    timesteps = ddim.timesteps.to(device=device, dtype=torch.long).contiguous()
    return ddim, alphas, timesteps


def alpha_sha256(alphas: torch.Tensor) -> str:
    raw = alphas.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def ddim_update(sample: torch.Tensor, epsilon: torch.Tensor,
                alpha_t: torch.Tensor, alpha_next: torch.Tensor) -> torch.Tensor:
    """Deterministic epsilon DDIM; alpha_next=1 returns the clean x0 endpoint."""
    alpha_t = alpha_t.to(sample.device, torch.float32)
    alpha_next = alpha_next.to(sample.device, torch.float32)
    value, noise = sample.float(), epsilon.float()
    predicted_x0 = (value - (1.0 - alpha_t).sqrt() * noise) / alpha_t.sqrt()
    result = (alpha_next.sqrt() * predicted_x0
              + (1.0 - alpha_next).clamp_min(0).sqrt() * noise)
    return result.to(sample.dtype)


def contract_metadata(ddim: DDIMScheduler, alphas: torch.Tensor,
                      timesteps: torch.Tensor) -> dict:
    cfg = ddim.config
    return {
        "implementation": "diffusers.DDIMScheduler coefficients + explicit adjacent-node update",
        "num_train_timesteps": int(cfg.num_train_timesteps),
        "beta_start": float(cfg.beta_start),
        "beta_end": float(cfg.beta_end),
        "beta_schedule": str(cfg.beta_schedule),
        "prediction_type": str(cfg.prediction_type),
        "clip_sample": bool(cfg.clip_sample),
        "steps_offset": int(cfg.steps_offset),
        "timestep_spacing": str(cfg.timestep_spacing),
        "teacher_timesteps": [int(x) for x in timesteps.cpu()],
        "terminal_alpha": 1.0,
        "terminal_convention": "last teacher node -> clean x0; not legacy latent identity",
        "scale_model_input": "identity for DDIM",
        "alphas_cumprod_dtype": "float32",
        "alphas_cumprod_sha256": alpha_sha256(alphas),
    }
