"""RGB reconstruction evaluation on the K=8 trajectory test caches.

This is the trajectory-checkpoint counterpart of ckpt_evaluation/test_eval.py.
It compares naive three-step, raw, and EMA endpoints with Teacher60 images.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import math
import sys
from pathlib import Path

import numpy as np
import pyiqa
import torch

try:
    from .config import MODELS, OUTPUT, get_model
    from .generate_multiseed_cache import default_output
except ImportError:
    from config import MODELS, OUTPUT, get_model
    from generate_multiseed_cache import default_output


METHODS = ("baseline", "raw", "ema")
ALL_METRICS = ("mse", "psnr", "pyiqa_PSNR", "ssim", "lpips")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty result: {path}")
    with path.open("w", newline="") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_backend(model: str):
    package = get_model(model, require_checkpoint=False, require_data=False).package
    sys.path.insert(0, str(package))
    return importlib.import_module("eval_common")


def make_batch(model: str, base_path: Path, cfg: float,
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
    return tuple(value.unsqueeze(0).to(device) for value in values)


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


def summarize(rows: list[dict], model: str, method: str, cfg: float) -> dict:
    subset = [row for row in rows if row["method"] == method]
    result = {"model": model, "method": method, "cfg": cfg, "n": len(subset)}
    result.update({name: float(np.mean([float(row[name]) for row in subset]))
                   for name in ALL_METRICS})
    values = ", ".join(f"{name}={result[name]:.6f}" for name in ALL_METRICS)
    print(f"{model}/{method}/cfg={cfg:g}: n={len(subset)}, {values}")
    return result


def merge(args: argparse.Namespace) -> None:
    pattern = f"{args.model}_cfg-{args.cfg:g}_*.csv"
    shards = [path for path in sorted(args.output.glob(pattern))
              if path.stem.rsplit("_", 1)[-1].count("-") == 1]
    if not shards:
        raise FileNotFoundError(f"No shards matching {pattern} in {args.output}")
    rows = [row for path in shards for row in read_csv(path)]
    keyed = {(row["group"], row["candidate_index"], row["method"]): row
             for row in rows}
    merged = list(keyed.values())
    expected = 100 * 8 * len(METHODS)
    if len(merged) != expected:
        raise ValueError(f"Expected {expected} unique rows, found {len(merged)}")
    merged.sort(key=lambda row: (int(row["group"]), int(row["candidate_index"]),
                                 METHODS.index(row["method"])))
    target = args.output / f"{args.model}_cfg-{args.cfg:g}.csv"
    write_csv(target, merged)
    results = [summarize(merged, args.model, method, args.cfg) for method in METHODS]
    summary_path = args.output / "summary.csv"
    existing = read_csv(summary_path) if summary_path.exists() else []
    keys = {(row["model"], row["method"], str(row["cfg"])) for row in results}
    existing = [row for row in existing
                if (row.get("model"), row.get("method"), row.get("cfg")) not in keys]
    write_csv(summary_path, existing + results)
    print(f"Merged {len(merged)} rows from {len(shards)} shards into {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--cfg", type=float, default=3, choices=(1, 3, 5, 7, 9))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=100)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    args.data = args.data or default_output(args.model)
    args.output = args.output or OUTPUT / "test_multiseed"
    args.output.mkdir(parents=True, exist_ok=True)
    if args.merge:
        merge(args)
        return

    metadata = __import__("json").loads((args.data / "metadata.json").read_text())
    if not metadata.get("complete") or int(metadata.get("K", 0)) != 8:
        raise RuntimeError(f"K=8 multiseed cache is not finalized: {args.data}")
    config = get_model(args.model, args.checkpoint, args.data)
    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)
    models = metric_models(device)
    backend = load_backend(args.model)
    saved = backend.load_checkpoint(config.checkpoint)
    if args.model == "sd15":
        student, alphas = backend.build_student(saved, device)
    else:
        student = backend.build_student(saved, device)
        alphas = torch.load(args.data / "alphas_cumprod.pt", map_location="cpu",
                            weights_only=True).float().to(device)
        expected = saved["args"].get("cache_alpha_sha256")
        actual = metadata["source_metadata"]["scheduler"]["alphas_cumprod_sha256"]
        if expected != actual:
            raise ValueError(f"Checkpoint/cache alpha mismatch: {expected} != {actual}")
    vae = backend.build_vae(saved, device)
    groups = sorted((args.data / "test/groups").glob("group_*"))[args.start:args.end]
    if not groups:
        raise FileNotFoundError(f"No groups in [{args.start}, {args.end}) under {args.data}")

    rows = []
    for group_path in groups:
        for base_path in sorted(group_path.glob("seeds/seed_*/base.pt")):
            base = torch.load(base_path, map_location="cpu", weights_only=False)
            batch = make_batch(args.model, base_path, args.cfg, device)
            reference = backend.decode(vae, batch[-1])
            for method in METHODS:
                backend.select_weights(student, saved, method)
                terminal = backend.infer(student, alphas, batch, saved["args"]["timesteps"])
                image = backend.decode(vae, terminal)
                rows.append({
                    "model": args.model,
                    "group": int(base["group_id"]),
                    "prompt_index": int(base["prompt_index"]),
                    "candidate_index": int(base["candidate_index"]),
                    "seed": int(base["seed"]),
                    "cfg": args.cfg,
                    "method": method,
                    **calculate_metrics(image, reference, models),
                })
        print(f"{args.model} cfg={args.cfg:g}: group {group_path.name} complete", flush=True)
    write_csv(args.output / f"{args.model}_cfg-{args.cfg:g}_{args.start}-{args.end}.csv", rows)
    for method in METHODS:
        summarize(rows, args.model, method, args.cfg)


if __name__ == "__main__":
    main()
