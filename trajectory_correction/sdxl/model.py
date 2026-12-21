"""SDXL student: one frozen BF16 UNet and three FP32 CFG-conditioned LoRAs."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


DEFAULT_TIMESTEPS = (666, 333, 0)
LORA_TARGETS = ("to_q", "to_k", "to_v", "to_out.0")


class CFGFourierFeatures(nn.Module):
    def __init__(self, frequencies: int = 16, cfg_max: float = 9.0):
        super().__init__()
        omega = torch.pow(2.0, torch.linspace(0.0, 4.0, frequencies))
        self.register_buffer("omega", omega * math.pi / (cfg_max - 1.0))
        self.output_dim = 2 * frequencies + 1
        self.cfg_max = float(cfg_max)

    def forward(self, cfg: torch.Tensor) -> torch.Tensor:
        offset = cfg.float().reshape(-1, 1) - 1.0
        angle = offset * self.omega.reshape(1, -1)
        return torch.cat((offset / (self.cfg_max - 1.0), angle.sin(), angle.cos()), dim=1)


@dataclass
class _ActiveAdapter:
    step: int | None = None
    cfg_features: torch.Tensor | None = None


class _LoRABranch(nn.Module):
    """FP32 adapter arithmetic around a BF16 frozen projection."""

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float,
                 cfg_features: int):
        super().__init__()
        self.down = nn.Linear(in_features, rank, bias=False, dtype=torch.float32)
        self.up = nn.Linear(rank, out_features, bias=False, dtype=torch.float32)
        self.cfg_gate = nn.Linear(cfg_features, rank, bias=True, dtype=torch.float32)
        self.scale = float(alpha) / rank
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.cfg_gate.weight)
        nn.init.zeros_(self.cfg_gate.bias)

    def forward(self, value: torch.Tensor, cfg_features: torch.Tensor) -> torch.Tensor:
        gate = 1.0 + torch.tanh(self.cfg_gate(cfg_features.float()))
        while gate.ndim < value.ndim:
            gate = gate.unsqueeze(1)
        result = self.up(self.down(value.float()) * gate) * self.scale
        return result.to(value.dtype)


class StepCFGLoraLinear(nn.Module):
    def __init__(self, base: nn.Linear, context: _ActiveAdapter, steps: int,
                 rank: int, alpha: float, cfg_features: int):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.adapters = nn.ModuleList([
            _LoRABranch(base.in_features, base.out_features, rank, alpha, cfg_features)
            for _ in range(steps)
        ])
        object.__setattr__(self, "_context", context)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        context = self._context
        if context.step is None or context.cfg_features is None:
            raise RuntimeError("LoRA context inactive; call student.denoise()")
        if context.step == -1:
            return self.base(value)
        return self.base(value) + self.adapters[context.step](value, context.cfg_features)


class SDXLStepCFGLora(nn.Module):
    def __init__(self, unet: nn.Module, rank: int = 64, alpha: float = 64.0,
                 steps: int = 3, cfg_max: float = 9.0,
                 targets: tuple[str, ...] = LORA_TARGETS):
        super().__init__()
        if steps != 3:
            raise ValueError("This architecture requires exactly three trajectory adapters")
        self.unet = unet
        self.rank = int(rank)
        self.steps = int(steps)
        self.targets = tuple(targets)
        self.unet.requires_grad_(False)
        if hasattr(self.unet, "disable_gradient_checkpointing"):
            self.unet.disable_gradient_checkpointing()
        self.cfg_encoder = CFGFourierFeatures(cfg_max=cfg_max)
        self._active = _ActiveAdapter()
        replaced = self._inject(self.unet, "", alpha)
        if not replaced:
            raise ValueError(f"No SDXL attention projections matched {self.targets}")
        self.replaced_modules = tuple(replaced)

    def _inject(self, module: nn.Module, prefix: str, alpha: float) -> list[str]:
        replaced = []
        for name, child in list(module.named_children()):
            path = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and any(
                    path == target or path.endswith("." + target) for target in self.targets):
                setattr(module, name, StepCFGLoraLinear(
                    child, self._active, self.steps, self.rank, alpha,
                    self.cfg_encoder.output_dim,
                ))
                replaced.append(path)
            else:
                replaced.extend(self._inject(child, path, alpha))
        return replaced

    @contextmanager
    def _activate(self, step_index: int, cfg: torch.Tensor):
        if not -1 <= int(step_index) < self.steps:
            raise IndexError(f"step_index must be in [-1,{self.steps - 1}]")
        previous = self._active.step, self._active.cfg_features
        self._active.step = int(step_index)
        self._active.cfg_features = self.cfg_encoder(cfg)
        try:
            yield
        finally:
            self._active.step, self._active.cfg_features = previous

    def denoise(self, sample: torch.Tensor, timestep: int | torch.Tensor,
                encoder_hidden_states: torch.Tensor,
                added_cond_kwargs: dict[str, torch.Tensor], cfg: torch.Tensor,
                step_index: int, checkpoint_call: bool = True) -> torch.Tensor:
        if not isinstance(timestep, torch.Tensor):
            timestep = torch.full((sample.shape[0],), int(timestep), device=sample.device,
                                  dtype=torch.long)
        elif timestep.ndim == 0:
            timestep = timestep.expand(sample.shape[0])

        def call(x, time, text, scale, pooled, time_ids):
            with self._activate(step_index, scale):
                return self.unet(
                    x.to(dtype=self.unet.dtype), time, encoder_hidden_states=text,
                    added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids},
                    return_dict=False,
                )[0]

        pooled = added_cond_kwargs["text_embeds"]
        time_ids = added_cond_kwargs["time_ids"]
        if checkpoint_call and torch.is_grad_enabled():
            return checkpoint(call, sample, timestep, encoder_hidden_states, cfg,
                              pooled, time_ids, use_reentrant=False)
        return call(sample, timestep, encoder_hidden_states, cfg, pooled, time_ids)

    def trainable_state(self) -> dict[str, torch.Tensor]:
        return {name: value.detach().cpu().clone() for name, value in self.named_parameters()
                if value.requires_grad}

    def restore(self, state: dict[str, torch.Tensor]) -> None:
        trainable = {name: value for name, value in self.named_parameters()
                     if value.requires_grad}
        if set(state) != set(trainable):
            missing = sorted(set(trainable) - set(state))
            extra = sorted(set(state) - set(trainable))
            raise ValueError(f"Checkpoint mismatch; missing={missing[:5]}, extra={extra[:5]}")
        with torch.no_grad():
            for name, value in state.items():
                trainable[name].copy_(value)

    def adapter_parameter_names(self, step_index: int) -> list[str]:
        token = f".adapters.{int(step_index)}."
        return [name for name, value in self.named_parameters()
                if value.requires_grad and token in name]
