"""The same CFG1 Recipe final-sample objective used by SD1.5."""

from __future__ import annotations

import torch


def endpoint_loss(terminal: torch.Tensor, target: torch.Tensor, decode):
    if terminal.shape != target.shape or target.requires_grad:
        raise ValueError("Target must be detached and match the terminal latent")
    # Decode the detached target first so its VAE activations are freed before
    # retaining the much larger differentiable 1024x1024 student decode graph.
    with torch.no_grad():
        target_rgb = decode(target).float()
    student_rgb = decode(terminal).float()
    pixel_mse = (student_rgb - target_rgb).square().flatten(1).mean(1)
    latent_mse = (terminal.float() - target.float()).square().flatten(1).mean(1)
    loss = 0.1 * torch.log(pixel_mse + 1e-6).mean() + 0.05 * latent_mse.mean()
    return loss, pixel_mse.detach(), latent_mse.detach()
