"""Differentiable FLUX.1 Euler steps in packed latent coordinates.

Teacher follows Diffusers 0.38.0 BF16 arithmetic; student uses FP32 states,
BF16 frozen backbone and FP32 trainable LoRAs. No implicit true CFG.
"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

MODEL_REVISIONS = {
    "black-forest-labs/FLUX.1-dev": "3de623fc3c33e44ffbe2bad470d0f45bccf2eb21",
    "black-forest-labs/FLUX.1-schnell": "741f7c3ce8b383c54771c7003378a50191e9efe9",
    "frankjoshua/FLUX.1-schnell": "741f7c3ce8b383c54771c7003378a50191e9efe9",
}
LORA_TARGETS = ["to_q", "to_k", "to_v", "add_q_proj", "add_k_proj",
                "add_v_proj", "to_out.0", "to_add_out"]


def model_kwargs(cfg):
    return dict(revision=cfg.get("revision"), cache_dir=cfg.get("cache_dir"),
                local_files_only=cfg.get("local_files_only", False))


def validate_nodes(nodes):
    nodes = [float(x) for x in nodes]
    if len(nodes) < 2 or nodes[0] != 1 or nodes[-1] != 0 or not all(
            np.isfinite(a) and a > b for a, b in zip(nodes, nodes[1:])):
        raise ValueError("Effective sigma nodes must strictly decrease from 1 to 0")
    return nodes


def pack(x):
    b, c, h, w = x.shape
    if h % 2 or w % 2:
        raise ValueError("Latent dimensions must be even")
    return x.reshape(b, c, h//2, 2, w//2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, h*w//4, c*4)


def unpack(x, resolution):
    b, n, c = x.shape
    side = resolution//16
    if resolution % 16 or n != side*side or c != 64:
        raise ValueError("Expected FLUX.1 packed latents [B,(resolution/16)^2,64]")
    return x.reshape(b, side, side, 16, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(b, 16, side*2, side*2)


def noise(seeds, resolution):
    # Generate unpacked FP32 Gaussian noise on CPU, then pack. Save this convention.
    return pack(torch.stack([torch.randn(16, resolution//8, resolution//8,
        generator=torch.Generator("cpu").manual_seed(int(seed))) for seed in seeds]))


def position_ids(resolution, text_length, device, dtype):
    side = resolution//16
    ids = torch.zeros(side, side, 3, device=device, dtype=dtype)
    ids[..., 1] = torch.arange(side, device=device)[:, None]
    ids[..., 2] = torch.arange(side, device=device)[None, :]
    return ids.reshape(-1, 3), torch.zeros(text_length, 3, device=device, dtype=dtype)


def schedule(cfg, steps, device="cpu"):
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.flux.pipeline_flux import calculate_shift
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        cfg["model_id"], subfolder="scheduler", **model_kwargs(cfg))
    if scheduler.config.stochastic_sampling or scheduler.config.invert_sigmas:
        raise ValueError("Only deterministic descending FlowMatch Euler is supported")
    mu = calculate_shift((cfg["resolution"]//16)**2,
        scheduler.config.base_image_seq_len, scheduler.config.max_image_seq_len,
        scheduler.config.base_shift, scheduler.config.max_shift)
    scheduler.set_timesteps(steps, device=device,
        sigmas=np.linspace(1., 1./steps, steps), mu=mu)
    return scheduler


def velocity(net, x, sigma, condition, guidance, resolution, *, native_time=False):
    dtype = next(net.parameters()).dtype
    tokens, pooled = (v.to(dtype) for v in condition)
    value = x.to(dtype)
    # Native pipeline rounds timestep*1000 to the latent dtype before /1000.
    t = torch.as_tensor(sigma, device=x.device, dtype=torch.float32).expand(len(x))
    t = (t*1000).to(dtype)/1000 if native_time else t
    img_ids, txt_ids = position_ids(resolution, tokens.shape[1], x.device, dtype)
    g = torch.full((len(x),), float(guidance), device=x.device, dtype=torch.float32) if net.config.guidance_embeds else None
    return net(hidden_states=value, timestep=t, guidance=g, encoder_hidden_states=tokens,
        pooled_projections=pooled, img_ids=img_ids, txt_ids=txt_ids, return_dict=False)[0]


def teacher_step(net, cfg):
    net.eval().requires_grad_(False)
    @torch.no_grad()
    def step(x, t, t_next, condition, index):
        del index
        x = x.bfloat16()
        v = velocity(net, x, t, condition, cfg["guidance"], cfg["resolution"], native_time=True)
        dt = torch.as_tensor(t_next, device=x.device, dtype=torch.float32)-torch.as_tensor(t, device=x.device, dtype=torch.float32)
        # Do not upcast v before dt*v: native scheduler's BF16 product matters.
        return (x.float()+dt*v).to(v.dtype)
    return step


class Student(nn.Module):
    def __init__(self, net, resolution, guidance, rank=16, steps=4):
        super().__init__()
        if rank <= 0 or steps <= 0:
            raise ValueError("rank and steps must be positive")
        from peft import LoraConfig
        self.net = net.requires_grad_(False)
        self.resolution, self.guidance, self.steps = resolution, guidance, steps
        self.checkpoint_calls = True
        # Whole-call checkpointing binds the correct adapter during recomputation.
        # Nested block checkpointing would otherwise see the last selected adapter.
        self.net.disable_gradient_checkpointing()
        for k in range(steps):
            self.net.add_adapter(LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.,
                target_modules=LORA_TARGETS, init_lora_weights=True, bias="none"),
                adapter_name=f"step_{k}")
        for name, p in self.net.named_parameters():
            if "lora_" in name:
                p.data = p.data.float()
        self.set_trainability()

    def set_trainability(self):
        for name, p in self.net.named_parameters():
            p.requires_grad_("lora_" in name)

    def forward(self, x, t, t_next, condition, index):
        if not 0 <= index < self.steps:
            raise ValueError("No adapter for this step")
        def fn(value, *embeddings):
            self.net.set_adapter(f"step_{index}")
            self.set_trainability()
            return velocity(self.net, value, t, embeddings, self.guidance, self.resolution)
        v = checkpoint(fn, x.float(), *condition, use_reentrant=False) if (
            self.checkpoint_calls and torch.is_grad_enabled()) else fn(x.float(), *condition)
        return x.float()+(t_next-t)*v.float()


def load_transformer(cfg, device="cuda"):
    from diffusers import FluxTransformer2DModel
    return FluxTransformer2DModel.from_pretrained(cfg["model_id"], subfolder="transformer",
        torch_dtype=torch.bfloat16, **model_kwargs(cfg)).to(device).eval().requires_grad_(False)


class Decode:
    def __init__(self, vae, resolution):
        self.vae, self.resolution = vae.eval().requires_grad_(False), resolution

    def __call__(self, latent):
        def fn(z):
            z = unpack(z, self.resolution).to(next(self.vae.parameters()).dtype)
            z = z/self.vae.config.scaling_factor+self.vae.config.shift_factor
            return self.vae.decode(z, return_dict=False)[0]
        return checkpoint(fn, latent, use_reentrant=False) if (
            torch.is_grad_enabled() and latent.requires_grad) else fn(latent)


def load_decode(cfg, device="cuda"):
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(cfg["model_id"], subfolder="vae",
        torch_dtype=torch.bfloat16, **model_kwargs(cfg)).to(device)
    return Decode(vae, cfg["resolution"])
