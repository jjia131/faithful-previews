"""The pixel-space DDIM and input-correction conventions used in the paper."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint


def alphas():
    betas = np.linspace(.0001, .02, 1000, dtype=np.float64)
    return torch.from_numpy(np.cumprod(1 - betas)).float()


def timesteps(steps, offset=0):
    if not 1 <= steps <= 1000:
        raise ValueError('steps must be between 1 and 1000')
    grid = (np.arange(steps) * (1000 // steps))[::-1].copy() + offset
    if grid.min() < 0 or grid.max() >= 1000:
        raise ValueError('Timestep offset exceeds the training grid')
    return tuple(int(t) for t in grid)


def ddim(model, initial, alpha, grid, *, gradients=False):
    x = initial
    alpha = alpha.to(x.device)
    for index, t in enumerate(grid):
        # Bind t for backward recomputation through each frozen denoiser call.
        def predict(value, t=t):
            return model(value, t).sample
        epsilon = checkpoint(predict, x, use_reentrant=False) if gradients else predict(x)
        a = alpha[t]
        next_a = alpha[grid[index + 1]] if index + 1 < len(grid) else alpha.new_tensor(1.)
        x0 = ((x - (1 - a).sqrt() * epsilon) / a.sqrt()).clamp(-1, 1)
        epsilon = (x - a.sqrt() * x0) / (1 - a).sqrt().clamp_min(1e-12)
        x = next_a.sqrt() * x0 + (1 - next_a).sqrt() * epsilon
    return x


def correct(initial, delta, scale=1.):
    candidate = initial + scale * delta
    ratio = initial.flatten(1).norm(dim=1).clamp_min(1e-8) / candidate.flatten(1).norm(dim=1).clamp_min(1e-8)
    return candidate * ratio.reshape(-1, 1, 1, 1)


def load_corrector(kind, path):
    if kind == 'resunet':
        from .model_unet import ResUNet
        model = ResUNet()
    elif kind == 'resunet_attn':
        from .model_unet_attn import ResUNetAttn
        model = ResUNetAttn()
    else:
        raise ValueError(f'Unsupported corrector: {kind}')
    saved = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    state = saved.get('model')
    if state is None:
        raise ValueError('Input checkpoint requires a model state dict')
    clean = {}
    for name, value in state.items():
        while name.startswith(('module.', '_orig_mod.')):
            name = name.split('.', 1)[1]
        clean[name] = value
    model.load_state_dict(clean, strict=True)
    return model.eval().requires_grad_(False)


def optimize_noise(model, initial, target, alpha, grid, updates, lr):
    """Oracle access only: Adam, cosine decay, best target-MSE iterate per image."""
    import math
    z = initial.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([z], lr=lr, eps=1e-8)
    best_noise = z.detach().clone()
    best_error = torch.full((len(z),), float('inf'), device=z.device)
    for step in range(updates + 1):
        optimizer.zero_grad(set_to_none=True)
        output = ddim(model, z, alpha, grid, gradients=True)
        errors = ((output - target) * .5).square().flatten(1).mean(1)
        with torch.no_grad():
            improved = errors < best_error
            best_noise[improved] = z.detach()[improved]
            best_error = torch.minimum(best_error, errors.detach())
        if step == updates:
            break
        errors.sum().backward()
        for group in optimizer.param_groups:
            group['lr'] = lr * (.01 + .99 * .5 * (1 + math.cos(math.pi * step / updates)))
        optimizer.step()
    return best_noise.detach()
