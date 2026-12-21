"""Correct differentiable multi-transition DDIM rollout for SD1.5."""

from __future__ import annotations

import torch

from model import DEFAULT_TIMESTEPS, SD15StepCFGLora


def _validate_timesteps(timesteps: tuple[int, ...], train_timesteps: int,
                        expected_steps: int) -> None:
    if len(timesteps) != expected_steps:
        raise ValueError(
            f"Expected {expected_steps} timesteps for {expected_steps} LoRA adapters, "
            f"got {len(timesteps)}"
        )
    if not all(a > b for a, b in zip(timesteps, timesteps[1:])):
        raise ValueError("Timesteps must be strictly decreasing")
    if timesteps[-1] != 0 or timesteps[0] >= train_timesteps:
        raise ValueError("Schedule must end at 0 and remain inside the training schedule")


def ddim_update(sample: torch.Tensor, epsilon: torch.Tensor, alpha_t: torch.Tensor,
                alpha_next: torch.Tensor) -> torch.Tensor:
    """Deterministic epsilon-prediction DDIM update; alpha_next=1 is terminal x0."""
    alpha_t = alpha_t.to(sample.device, torch.float32)
    alpha_next = alpha_next.to(sample.device, torch.float32)
    x = sample.float()
    eps = epsilon.float()
    predicted_x0 = (x - (1.0 - alpha_t).sqrt() * eps) / alpha_t.sqrt()
    return (alpha_next.sqrt() * predicted_x0
            + (1.0 - alpha_next).clamp_min(0).sqrt() * eps).to(sample.dtype)


def rollout(student: SD15StepCFGLora, noise: torch.Tensor,
            positive: torch.Tensor, negative: torch.Tensor, cfg: torch.Tensor,
            alphas_cumprod: torch.Tensor,
            timesteps: tuple[int, ...] = DEFAULT_TIMESTEPS,
            checkpoint_calls: bool = True) -> torch.Tensor:
    """Return all consecutive student states as [B,steps,C,H,W]."""
    timesteps = tuple(int(t) for t in timesteps)
    _validate_timesteps(timesteps, len(alphas_cumprod), student.steps)
    cfg = cfg.to(noise.device, torch.float32).reshape(-1)
    if cfg.numel() == 1:
        cfg = cfg.expand(noise.shape[0])
    if cfg.numel() != noise.shape[0]:
        raise ValueError("CFG must contain one value per sample")

    state, states = noise, []
    for index, timestep in enumerate(timesteps):
        model_input = torch.cat((state, state), dim=0)
        text = torch.cat((negative, positive), dim=0)
        adapter_cfg = torch.cat((cfg, cfg), dim=0)
        epsilon_u, epsilon_c = student.denoise(
            model_input, timestep, text, adapter_cfg, index, checkpoint_calls
        ).chunk(2)
        shape = (-1,) + (1,) * (state.ndim - 1)
        epsilon = epsilon_u + cfg.reshape(shape).to(epsilon_u.dtype) * (epsilon_c - epsilon_u)
        next_timestep = timesteps[index + 1] if index + 1 < len(timesteps) else -1
        alpha_t = alphas_cumprod[timestep]
        alpha_next = (alphas_cumprod[next_timestep] if next_timestep >= 0
                      else torch.ones((), device=alphas_cumprod.device))
        state = ddim_update(state, epsilon, alpha_t, alpha_next)
        states.append(state)
    return torch.stack(states, dim=1)
