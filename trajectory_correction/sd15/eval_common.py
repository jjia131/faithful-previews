"""Shared inference, metrics, and checkpoint utilities for test evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel

from model import DEFAULT_TIMESTEPS, SD15StepCFGLora
from model_source import resolve_model_source
from trajectory import rollout


METHODS = ("baseline", "raw", "ema")
ALL_METRICS = ("latent_mse", "mse", "psnr", "pyiqa_psnr", "ssim", "lpips")


def load_checkpoint(path: str | Path) -> dict:
    path = Path(path)
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    missing = {"student", "ema", "args", "update"} - set(saved)
    if missing:
        raise ValueError(f"{path} is missing checkpoint keys: {sorted(missing)}")
    args = saved["args"]
    adapter_count = int(args.get("adapter_count", 0))
    timesteps = tuple(int(value) for value in args.get("timesteps", ()))
    if adapter_count <= 0 or adapter_count != len(timesteps):
        raise ValueError(
            f"Checkpoint has {adapter_count} adapters but {len(timesteps)} timesteps"
        )
    return saved


def build_student(saved: dict, device: torch.device) -> tuple[SD15StepCFGLora, torch.Tensor]:
    args = saved["args"]
    model_id = resolve_model_source(args)
    unet = UNet2DConditionModel.from_pretrained(
        model_id, subfolder="unet", local_files_only=False, torch_dtype=torch.float32
    )
    student = SD15StepCFGLora(
        unet, rank=int(args["rank"]), alpha=float(args["alpha"]),
        steps=int(args["adapter_count"]),
    ).to(device).eval()
    scheduler = DDIMScheduler.from_pretrained(
        model_id, subfolder="scheduler", local_files_only=False
    )
    return student, scheduler.alphas_cumprod.to(device)


def build_vae(saved: dict, device: torch.device) -> AutoencoderKL:
    vae = AutoencoderKL.from_pretrained(
        resolve_model_source(saved["args"]), subfolder="vae", local_files_only=False,
        torch_dtype=torch.bfloat16,
    ).to(device).eval().requires_grad_(False)
    vae.enable_slicing()
    return vae


def select_weights(student: SD15StepCFGLora, saved: dict, method: str) -> None:
    if method == "baseline":
        # Zero output projections recover the shared frozen UNet even after another
        # method was selected on this same memory-saving model instance.
        with torch.no_grad():
            for name, parameter in student.named_parameters():
                if name.endswith(".up.weight"):
                    parameter.zero_()
        return
    if method not in ("raw", "ema"):
        raise ValueError(f"Unknown method: {method}")
    student.restore(saved["student" if method == "raw" else "ema"])


@torch.inference_mode()
def infer(student: SD15StepCFGLora, alphas: torch.Tensor, batch,
          timesteps=DEFAULT_TIMESTEPS) -> torch.Tensor:
    noise, positive, negative, cfg, _ = batch
    return rollout(
        student, noise, positive, negative, cfg, alphas,
        tuple(int(t) for t in timesteps), checkpoint_calls=False,
    )[:, -1]


@torch.inference_mode()
def decode(vae: AutoencoderKL, latent: torch.Tensor) -> torch.Tensor:
    value = latent.to(dtype=vae.dtype) / vae.config.scaling_factor
    return vae.decode(value, return_dict=False)[0].float()


def load_batch(base_path: Path, cfg: float, device: torch.device) -> tuple:
    """Load a single multiseed base.pt + its teacher target as a batch-of-1."""
    base = torch.load(base_path, map_location="cpu", weights_only=False)
    target = torch.load(base_path.parent / "targets" / f"cfg_{cfg:g}.pt",
                        map_location="cpu", weights_only=False)
    values = (base["noise"].float(), base["prompt_embeds"].float(),
              base["negative_prompt_embeds"].float(),
              torch.tensor(float(cfg), dtype=torch.float32),
              target["teacher_latent"].float())
    return base, tuple(v.unsqueeze(0).to(device) for v in values)


def metric_models(device: torch.device) -> dict:
    import pyiqa
    return {
        "pyiqa_psnr": pyiqa.create_metric("psnr", device=device),
        "ssim": pyiqa.create_metric("ssim", device=device),
        "lpips": pyiqa.create_metric("lpips-vgg", device=device),
    }


def per_image_metrics(pred_latent: torch.Tensor, target_latent: torch.Tensor,
                      pred_rgb: torch.Tensor, target_rgb: torch.Tensor,
                      iqa: dict | None = None) -> dict[str, torch.Tensor]:
    latent_mse = (pred_latent.float() - target_latent.float()).square().flatten(1).mean(1)
    # Normalize to [0,1] for all RGB metrics (matches the CFG evaluator).
    pred_01 = ((pred_rgb.float() + 1.0) / 2.0).clamp(0, 1)
    tgt_01 = ((target_rgb.float() + 1.0) / 2.0).clamp(0, 1)
    mse = (pred_01 - tgt_01).square().flatten(1).mean(1)
    psnr = -10.0 * torch.log10(mse.clamp_min(1e-12))
    result = {"latent_mse": latent_mse, "mse": mse, "psnr": psnr}
    if iqa is not None:
        for name, model in iqa.items():
            scores = []
            for i in range(pred_01.shape[0]):
                scores.append(model(pred_01[i:i+1], tgt_01[i:i+1]).squeeze())
            result[name] = torch.stack(scores)
    return result


def summarize(rows: list[dict]) -> dict:
    result = {"count": len(rows), "overall": {}, "by_cfg": {}, "per_cfg": {}}
    for method in METHODS:
        chosen = [row for row in rows if row["method"] == method]
        if chosen:
            result["overall"][method] = _mean_metrics(chosen)
        cfg_values = sorted({float(row["cfg"]) for row in chosen})
        result["by_cfg"][method] = {
            str(cfg): _mean_metrics([row for row in chosen if float(row["cfg"]) == cfg])
            for cfg in cfg_values
        }
    # Also organize the same non-pooled CFG metrics as CFG -> method. This makes
    # each guidance scale a self-contained section in summary.json.
    for cfg in sorted({float(row["cfg"]) for row in rows}):
        cfg_rows = [row for row in rows if float(row["cfg"]) == cfg]
        result["per_cfg"][str(cfg)] = {
            method: _mean_metrics([row for row in cfg_rows if row["method"] == method])
            for method in METHODS
            if any(row["method"] == method for row in cfg_rows)
        }
    return result


def _mean_metrics(rows: list[dict]) -> dict:
    available = [k for k in ALL_METRICS if k in rows[0]]
    return {
        "count": len(rows),
        **{key: sum(float(row[key]) for row in rows) / len(rows)
           for key in available},
    }


def write_json(path: str | Path, value) -> None:
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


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
