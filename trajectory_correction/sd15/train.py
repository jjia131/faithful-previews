"""Train multi-step SD1.5 CFG-gated trajectory LoRAs."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint
from tqdm import tqdm

from data import EndpointCache
from loss import endpoint_loss
from model import DEFAULT_TIMESTEPS, SD15StepCFGLora
from trajectory import rollout


class TrainableRollout(nn.Module):
    """Put all trajectory transitions in one DDP forward."""

    def __init__(self, student, alphas_cumprod, timesteps):
        super().__init__()
        self.student = student
        self.register_buffer("alphas_cumprod", alphas_cumprod, persistent=False)
        self.timesteps = tuple(int(x) for x in timesteps)

    def forward(self, noise, positive, negative, cfg, checkpoint_calls=True):
        return rollout(self.student, noise, positive, negative, cfg,
                       self.alphas_cumprod, self.timesteps, checkpoint_calls)


def learning_rate(step: int, peak: float = 1e-5, warmup: int = 32,
                  horizon: int = 8192, minimum_fraction: float = 0.2) -> float:
    warmup_factor = min(1.0, step / warmup)
    progress = min(step / horizon, 1.0)
    cosine = minimum_fraction + (1.0 - minimum_fraction) * 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )
    return peak * warmup_factor * cosine


def sample_order(records: int, updates: int, global_batch: int, seed: int) -> np.ndarray:
    """Successive full-dataset NumPy permutations, matching the CFG1 Recipe."""
    required = updates * global_batch
    generator = np.random.default_rng(seed)
    pieces, count = [], 0
    while count < required:
        permutation = generator.permutation(records)
        pieces.append(permutation)
        count += len(permutation)
    return np.concatenate(pieces)[:required]


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path,
                        help="Checkpoint storage directory; defaults to --run")
    parser.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    parser.add_argument("--updates", type=int, default=8192)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--global-batch", type=int, default=16)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=64.0)
    parser.add_argument(
        "--timesteps", nargs="+", type=int, default=DEFAULT_TIMESTEPS,
        help="Strictly decreasing DDIM model timesteps ending at 0; one LoRA is created per value",
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--lr-horizon", type=int, default=8192)
    parser.add_argument("--min-lr-fraction", type=float, default=0.2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--save-every", type=int, default=256)
    parser.add_argument("--model-seed", type=int, default=20260908)
    parser.add_argument("--data-seed", type=int, default=20260914)
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def atomic_save(value, destination: Path):
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(destination)


def atomic_symlink(target_name: str, destination: Path):
    """Atomically point a small alias at a checkpoint in the same directory."""
    temporary = destination.with_name(destination.name + ".tmp-link")
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(target_name)
    temporary.replace(destination)


def make_decoder(vae):
    def decode(latent, use_checkpoint=True):
        def call(value):
            value = value.to(dtype=vae.dtype) / vae.config.scaling_factor
            return vae.decode(value, return_dict=False)[0].float()
        if use_checkpoint and torch.is_grad_enabled():
            return checkpoint(call, latent, use_reentrant=False)
        return call(latent)
    return decode



def main():
    args = arguments()
    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        local_rank = rank = 0
        world = 1
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if args.global_batch % world or (args.global_batch // world) % args.microbatch:
        raise ValueError("global-batch must be divisible by world-size and microbatch")
    accumulation = args.global_batch // (world * args.microbatch)
    torch.manual_seed(args.model_seed)
    torch.cuda.manual_seed_all(args.model_seed)

    unet = UNet2DConditionModel.from_pretrained(
        args.model, subfolder="unet", local_files_only=False, torch_dtype=torch.float32
    )
    scheduler = DDIMScheduler.from_pretrained(args.model, subfolder="scheduler",
                                               local_files_only=False)
    student = SD15StepCFGLora(
        unet, rank=args.rank, alpha=args.alpha, steps=len(args.timesteps)
    ).to(device)
    training_model = TrainableRollout(
        student, scheduler.alphas_cumprod.to(device), args.timesteps
    ).to(device)
    trainable = [parameter for parameter in training_model.parameters() if parameter.requires_grad]
    wrapped = (DDP(training_model, device_ids=[local_rank], broadcast_buffers=False,
                   find_unused_parameters=False, bucket_cap_mb=64)
               if distributed else training_model)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.999),
                                  eps=1e-8, weight_decay=args.weight_decay)

    vae = AutoencoderKL.from_pretrained(
        args.model, subfolder="vae", local_files_only=False, torch_dtype=torch.bfloat16
    ).to(device).eval().requires_grad_(False)
    vae.enable_slicing()
    decode = make_decoder(vae)
    train_data = EndpointCache(args.data, "train")
    order = sample_order(len(train_data), args.updates, args.global_batch, args.data_seed)

    checkpoint_dir = args.checkpoint_dir or args.run
    args.run.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    portable_args = dict(vars(args))
    for key in ("data", "run", "checkpoint_dir", "resume"):
        if portable_args[key] is not None:
            portable_args[key] = Path(portable_args[key]).name
    if Path(args.model).expanduser().exists():
        portable_args["model"] = Path(args.model).name
    config = dict(portable_args, local_model=Path(args.model).expanduser().exists(),
                  timesteps=list(args.timesteps), world_size=world,
                  accumulation=accumulation, adapter_count=len(args.timesteps),
                  architecture=(f"one frozen SD1.5 UNet + {len(args.timesteps)} "
                                "step-specific CFG-gated LoRAs"),
                  cfg_conditioning="fourier_rank_gate",
                  objective="CFG1 Recipe terminal 0.1*mean(log(pixel_mse_i+1e-6)) + 0.05*mean(latent_mse_i)",
                  rgb_range="continuous [-1,1]", intermediate_loss=False,
                  lora_targets=list(student.targets))
    update = 0
    ema = ({name: value.to(device) for name, value in student.trainable_state().items()}
           if rank == 0 else {})
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        resume_keys = ("model", "microbatch", "global_batch", "rank", "alpha",
                       "timesteps", "lr", "warmup", "lr_horizon", "min_lr_fraction",
                       "weight_decay", "grad_clip", "ema_decay", "save_every",
                       "model_seed", "data_seed", "world_size")
        changed = [key for key in resume_keys
                   if saved["args"].get(key) != config.get(key)]
        if changed:
            raise ValueError(f"Resume configuration changed: {changed}")
        if args.updates < int(saved["update"]):
            raise ValueError(
                f"--updates={args.updates} is below checkpoint update {saved['update']}"
            )
        student.restore(saved["student"])
        optimizer.load_state_dict(saved["optimizer"])
        ema = ({name: value.to(device) for name, value in saved["ema"].items()}
               if rank == 0 else {})
        update = int(saved["update"])

    if rank == 0:
        (args.run / "args.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
        log = (args.run / "loss.jsonl").open("a", buffering=1)
    else:
        log = None

    def save(name):
        if rank == 0:
            atomic_save(dict(format_version=2, student=student.trainable_state(),
                             ema={key: value.cpu() for key, value in ema.items()},
                             optimizer=optimizer.state_dict(), update=update, args=config),
                        checkpoint_dir / name)

    def save_numbered(final=False):
        """Write one physical checkpoint and update zero-cost aliases."""
        name = f"{update}.pt"
        save(name)
        if rank == 0:
            atomic_symlink(name, checkpoint_dir / "latest.pt")
            if checkpoint_dir.resolve() != args.run.resolve():
                external_target = str((checkpoint_dir / name).resolve())
                atomic_symlink(external_target, args.run / name)
                atomic_symlink(external_target, args.run / "latest.pt")
            if final:
                atomic_symlink(name, checkpoint_dir / "final.pt")
                if checkpoint_dir.resolve() != args.run.resolve():
                    atomic_symlink(str((checkpoint_dir / name).resolve()),
                                   args.run / "final.pt")

    if update == 0:
        save_numbered()
    progress = tqdm(total=args.updates, initial=update, disable=rank != 0)
    while update < args.updates:
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(3, device=device)
        global_ids = order[update * args.global_batch:(update + 1) * args.global_batch]
        local_count = args.global_batch // world
        local_ids = global_ids[rank * local_count:(rank + 1) * local_count]
        for microstep in range(accumulation):
            ids = local_ids[microstep * args.microbatch:(microstep + 1) * args.microbatch]
            noise, positive, negative, cfg, target = train_data.batch(ids, device)
            sync = microstep == accumulation - 1
            context = torch.enable_grad() if sync or not distributed else wrapped.no_sync()
            with context:
                terminal = wrapped(noise, positive, negative, cfg)[:, -1]
                loss, pixel_mse, latent_mse = endpoint_loss(terminal, target, decode)
                (loss / accumulation).backward()
            totals += torch.stack((loss.detach(), pixel_mse.mean(), latent_mse.mean())) / accumulation

        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
        finite = torch.tensor(float(torch.isfinite(grad_norm)), device=device)
        if distributed:
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            optimizer.zero_grad(set_to_none=True)
            continue
        next_update = update + 1
        lr = learning_rate(next_update, args.lr, args.warmup,
                           args.lr_horizon, args.min_lr_fraction)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        update = next_update
        if rank == 0:
            with torch.no_grad():
                current = dict(student.named_parameters())
                for name in ema:
                    ema[name].mul_(args.ema_decay).add_(current[name].detach(),
                                                        alpha=1.0 - args.ema_decay)
        if distributed:
            dist.all_reduce(totals)
            totals /= world
        if rank == 0:
            row = dict(update=update, loss=float(totals[0]), pixel_mse=float(totals[1]),
                       latent_mse=float(totals[2]), grad_norm=float(grad_norm), lr=lr)
            log.write(json.dumps(row) + "\n")
            progress.update(1)
            progress.set_postfix(loss=f"{row['loss']:.6f}")
        if update % args.save_every == 0:
            save_numbered()

    if rank == 0:
        if update % args.save_every:
            save_numbered(final=True)
        else:
            atomic_symlink(f"{update}.pt", checkpoint_dir / "latest.pt")
            atomic_symlink(f"{update}.pt", checkpoint_dir / "final.pt")
            if checkpoint_dir.resolve() != args.run.resolve():
                target = str((checkpoint_dir / f"{update}.pt").resolve())
                atomic_symlink(target, args.run / "latest.pt")
                atomic_symlink(target, args.run / "final.pt")
        (args.run / "complete.json").write_text(json.dumps({"update": update}) + "\n")
        log.close()
        progress.close()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
