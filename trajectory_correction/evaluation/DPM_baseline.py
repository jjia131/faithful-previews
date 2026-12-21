"""DPM++ baseline: n-step DPM++ with frozen UNet vs Teacher60 reference.

Usage:
    python DPM_baseline.py --model sdxl --steps 4 --cfg 7 --data /path/to/cache
    python DPM_baseline.py --model sd15 --steps 3 --cfg 3 --gpu 0
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import uuid
from pathlib import Path

import numpy as np
import pyiqa
import torch
from diffusers import AutoencoderKL, DDIMScheduler, DPMSolverMultistepScheduler, UNet2DConditionModel

try:
    from .config import OUTPUT, DATA_ROOT
    from .generate_multiseed_cache import default_output
except ImportError:
    from config import OUTPUT, DATA_ROOT
    from generate_multiseed_cache import default_output


MODEL_IDS = {
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
    "sd15": "stable-diffusion-v1-5/stable-diffusion-v1-5",
}

ALL_METRICS = ("mse", "psnr", "pyiqa_PSNR", "ssim", "lpips")


def load_unet(model: str, device: torch.device) -> UNet2DConditionModel:
    model_id = MODEL_IDS[model]
    dtype = torch.bfloat16 if model == "sdxl" else torch.float32
    kwargs = {"variant": "fp16", "use_safetensors": True} if model == "sdxl" else {}
    unet = UNet2DConditionModel.from_pretrained(
        model_id, subfolder="unet", local_files_only=False,
        torch_dtype=dtype, **kwargs,
    )
    if model == "sdxl":
        unet = unet.to(device, memory_format=torch.channels_last)
    else:
        unet = unet.to(device)
    return unet.eval().requires_grad_(False)


def load_vae(model: str, device: torch.device) -> AutoencoderKL:
    model_id = MODEL_IDS[model]
    vae = AutoencoderKL.from_pretrained(
        model_id, subfolder="vae", local_files_only=False,
        torch_dtype=torch.bfloat16, **({"use_safetensors": True} if model == "sdxl" else {}),
    ).to(device).eval().requires_grad_(False)
    vae.enable_slicing()
    return vae


def make_dpm_scheduler(model: str) -> DPMSolverMultistepScheduler:
    ddim = DDIMScheduler.from_pretrained(
        MODEL_IDS[model], subfolder="scheduler", local_files_only=False,
    )
    return DPMSolverMultistepScheduler.from_config(
        ddim.config,
        algorithm_type="dpmsolver++",
        solver_order=2,
        solver_type="midpoint",
        lower_order_final=True,
        final_sigmas_type="zero",
        thresholding=False,
        use_karras_sigmas=False,
        timestep_spacing="linspace",
    )


@torch.inference_mode()
def decode(vae: AutoencoderKL, latent: torch.Tensor) -> torch.Tensor:
    value = latent.to(dtype=vae.dtype) / vae.config.scaling_factor
    return vae.decode(value, return_dict=False)[0].float()


def load_batch(model: str, base_path: Path, cfg: float,
               device: torch.device) -> tuple:
    base = torch.load(base_path, map_location="cpu", weights_only=False)
    target = torch.load(base_path.parent / "targets" / f"cfg_{cfg:g}.pt",
                        map_location="cpu", weights_only=False)
    if model == "sd15":
        values = (base["noise"].float(), base["prompt_embeds"].float(),
                  base["negative_prompt_embeds"].float(),
                  torch.tensor(float(cfg), dtype=torch.float32),
                  target["teacher_latent"].float())
    else:
        values = (base["noise"].float(), base["prompt_embeds"],
                  base["negative_prompt_embeds"], base["pooled_prompt_embeds"],
                  base["negative_pooled_prompt_embeds"], base["time_ids"],
                  base["negative_time_ids"],
                  torch.tensor(float(cfg), dtype=torch.float32),
                  target["teacher_latent"].float())
    return base, tuple(v.unsqueeze(0).to(device) for v in values)


@torch.inference_mode()
def dpm_sample(unet: UNet2DConditionModel, scheduler: DPMSolverMultistepScheduler,
               model: str, batch: tuple, steps: int) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Run n-step DPM++ with classifier-free guidance using the frozen UNet."""
    if model == "sd15":
        noise, positive, negative, cfg, _teacher = batch
    else:
        noise, positive, negative, pooled, neg_pooled, time_ids, neg_time_ids, cfg, _teacher = batch

    scheduler.set_timesteps(steps, device=noise.device)
    used_timesteps = tuple(int(t) for t in scheduler.timesteps.cpu().tolist())
    state = noise.to(unet.dtype)
    cfg_val = cfg.to(noise.device, torch.float32).reshape(-1)
    shape = (-1,) + (1,) * (state.ndim - 1)

    for timestep in scheduler.timesteps:
        scaled = scheduler.scale_model_input(state, timestep)
        model_input = torch.cat((scaled, scaled), dim=0)
        text = torch.cat((negative, positive), dim=0)

        if model == "sd15":
            eps = unet(model_input.to(unet.dtype), timestep,
                       encoder_hidden_states=text.to(unet.dtype),
                       return_dict=False)[0]
        else:
            added_cond = {
                "text_embeds": torch.cat((neg_pooled, pooled), dim=0).to(unet.dtype),
                "time_ids": torch.cat((neg_time_ids, time_ids), dim=0).to(unet.dtype),
            }
            eps = unet(model_input.to(unet.dtype), timestep,
                       encoder_hidden_states=text.to(unet.dtype),
                       added_cond_kwargs=added_cond,
                       return_dict=False)[0]

        eps_u, eps_c = eps.float().chunk(2)
        eps_guided = eps_u + cfg_val.reshape(shape).to(eps_u.dtype) * (eps_c - eps_u)
        state = scheduler.step(eps_guided, timestep, state.float(), return_dict=False)[0].to(unet.dtype)

    return state.float(), used_timesteps


def metric_models(device: torch.device) -> dict:
    return {
        "pyiqa_PSNR": pyiqa.create_metric("psnr", device=device),
        "ssim": pyiqa.create_metric("ssim", device=device),
        "lpips": pyiqa.create_metric("lpips-vgg", device=device),
    }


@torch.inference_mode()
def calculate_metrics(image: torch.Tensor, reference: torch.Tensor,
                      models: dict) -> dict[str, float]:
    image = ((image.float() + 1.0) / 2.0).clamp(0, 1)
    reference = ((reference.float() + 1.0) / 2.0).clamp(0, 1)
    mse = float((image - reference).square().mean())
    return {
        "mse": mse,
        "psnr": -10.0 * math.log10(max(mse, 1e-12)),
        "pyiqa_PSNR": float(models["pyiqa_PSNR"](image, reference)),
        "ssim": float(models["ssim"](image, reference)),
        "lpips": float(models["lpips"](image, reference)),
    }


def append_csv(path: Path, rows: list[dict]) -> None:
    """Append rows to CSV, creating with header if the file does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="DPM++ baseline evaluation")
    parser.add_argument("--model", choices=("sdxl", "sd15"), required=True)
    parser.add_argument("--steps", type=int, required=True,
                        help="Number of DPM++ sampling steps")
    parser.add_argument("--cfg", type=float, default=7.0,
                        help="Classifier-free guidance scale")
    parser.add_argument("--data", type=Path, default=None,
                        help="Path to multiseed cache (default: auto from model)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output CSV path (appended to)")
    parser.add_argument("--start", type=int, default=0,
                        help="First group index (inclusive)")
    parser.add_argument("--end", type=int, default=100,
                        help="Last group index (exclusive)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--run-id", type=str, default=None,
                        help="Unique run identifier (default: auto-generated)")
    parser.add_argument("--group-id", type=str, default=None,
                        help="Experiment group identifier")
    args = parser.parse_args()

    data = args.data or default_output(args.model)
    output = args.output or (OUTPUT / "baselines" / f"dpm_{args.model}_{args.steps}step.csv")
    run_id = args.run_id or uuid.uuid4().hex[:12]
    group_id = args.group_id or f"dpm_{args.model}_{args.steps}step_cfg{args.cfg:g}"

    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)

    print(f"Loading {args.model} UNet + VAE ...", flush=True)
    unet = load_unet(args.model, device)
    vae = load_vae(args.model, device)
    scheduler = make_dpm_scheduler(args.model)
    metrics = metric_models(device)

    groups = sorted((data / "test/groups").glob("group_*"))[args.start:args.end]
    if not groups:
        raise FileNotFoundError(f"No groups in [{args.start}, {args.end}) under {data}")

    rows = []
    for group_path in groups:
        for base_path in sorted(group_path.glob("seeds/seed_*/base.pt")):
            base_data, batch = load_batch(args.model, base_path, args.cfg, device)
            teacher_latent = batch[-1]
            reference = decode(vae, teacher_latent)

            terminal, used_ts = dpm_sample(unet, scheduler, args.model, batch, args.steps)
            image = decode(vae, terminal)
            mets = calculate_metrics(image, reference, metrics)

            rows.append({
                "run_id": run_id,
                "group_id": group_id,
                "model": args.model,
                "sampler": "dpm++",
                "steps": args.steps,
                "cfg": args.cfg,
                "group": int(base_data["group_id"]),
                "prompt_index": int(base_data["prompt_index"]),
                "candidate_index": int(base_data["candidate_index"]),
                "seed": int(base_data["seed"]),
                "timesteps": ",".join(map(str, used_ts)),
                **mets,
            })
        print(f"[DPM++ {args.steps}-step] {args.model} cfg={args.cfg:g}: "
              f"{group_path.name} done", flush=True)

    append_csv(output, rows)
    print(f"\nAppended {len(rows)} rows to {output}")

    # Print summary
    for name in ALL_METRICS:
        vals = [r[name] for r in rows]
        print(f"  {name}: {np.mean(vals):.6f} ± {np.std(vals):.6f}")


if __name__ == "__main__":
    main()
