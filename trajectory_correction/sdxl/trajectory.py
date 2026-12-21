"""Differentiable multi-step SDXL DDIM rollout."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

SHARED = Path(__file__).resolve().parent
if str(SHARED) not in sys.path:
    sys.path.append(str(SHARED))
from schedule import ddim_update

from model import DEFAULT_TIMESTEPS, SDXLStepCFGLora


def rollout(student: SDXLStepCFGLora, noise: torch.Tensor,
            positive: torch.Tensor, negative: torch.Tensor,
            pooled: torch.Tensor, negative_pooled: torch.Tensor,
            time_ids: torch.Tensor, negative_time_ids: torch.Tensor,
            cfg: torch.Tensor, alphas_cumprod: torch.Tensor,
            timesteps: tuple[int, ...] = DEFAULT_TIMESTEPS,
            checkpoint_calls: bool = True) -> torch.Tensor:
    timesteps = tuple(int(x) for x in timesteps)
    if not timesteps or timesteps[-1] != 0:
        raise ValueError("SDXL student timesteps must end at zero")
    if len(timesteps) != student.steps:
        raise ValueError("Timestep count must match the number of adapters")
    if not all(a > b for a, b in zip(timesteps, timesteps[1:])):
        raise ValueError("Student timesteps must be strictly decreasing")
    cfg = cfg.to(noise.device, torch.float32).reshape(-1)
    if cfg.numel() == 1:
        cfg = cfg.expand(noise.shape[0])
    if cfg.numel() != noise.shape[0]:
        raise ValueError("CFG must contain one value per sample")

    state, states = noise.float(), []
    text = torch.cat((negative, positive), dim=0).to(dtype=student.unet.dtype)
    added = {
        "text_embeds": torch.cat((negative_pooled, pooled), dim=0).to(
            dtype=student.unet.dtype),
        "time_ids": torch.cat((negative_time_ids, time_ids), dim=0).to(
            dtype=student.unet.dtype),
    }
    adapter_cfg = torch.cat((cfg, cfg), dim=0)
    for index, timestep in enumerate(timesteps):
        model_input = torch.cat((state, state), dim=0)
        epsilon_u, epsilon_c = student.denoise(
            model_input, timestep, text, added, adapter_cfg, index, checkpoint_calls
        ).chunk(2)
        cfg_shape = (-1,) + (1,) * (state.ndim - 1)
        epsilon = epsilon_u + cfg.reshape(cfg_shape).to(epsilon_u.dtype) * (
            epsilon_c - epsilon_u
        )
        next_timestep = timesteps[index + 1] if index + 1 < len(timesteps) else -1
        alpha_next = (alphas_cumprod[next_timestep] if next_timestep >= 0
                      else torch.ones((), device=alphas_cumprod.device))
        state = ddim_update(state, epsilon, alphas_cumprod[timestep], alpha_next)
        states.append(state)
    return torch.stack(states, dim=1)
