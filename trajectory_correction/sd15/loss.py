"""CFG1 Recipe endpoint objective, adapted only for SD1.5 latent decoding."""

from __future__ import annotations

import torch


def endpoint_loss(terminal: torch.Tensor, target: torch.Tensor, decode):
    """Return recipe loss and detached per-image pixel/latent MSE.

    ``decode`` must return continuous RGB in [-1,1]. Its parameters may be
    frozen, but it must preserve gradients with respect to ``terminal``.
    """
    if terminal.shape != target.shape or target.requires_grad:
        raise ValueError("Target must be detached and match the terminal latent")
    student_rgb = decode(terminal).float()
    with torch.no_grad():
        target_rgb = decode(target).float()
    pixel_mse = (student_rgb - target_rgb).square().flatten(1).mean(1)
    latent_mse = (terminal.float() - target.float()).square().flatten(1).mean(1)
    loss = 0.1 * torch.log(pixel_mse + 1e-6).mean() + 0.05 * latent_mse.mean()
    return loss, pixel_mse.detach(), latent_mse.detach()
