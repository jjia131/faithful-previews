"""Generate candidates 1--7 and Teacher60 targets for trajectory Top-K."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import torch
from diffusers import UNet2DConditionModel

try:
    from .config import MODELS, ROOT, DATA_ROOT, get_model
except ImportError:
    from config import MODELS, ROOT, DATA_ROOT, get_model


CFGS = (1, 3, 5, 7, 9)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--gpu", type=int, default=0,
                        help="Visible CUDA index; launch script uses cuda:0 per worker")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def atomic_save(value, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def default_output(model: str) -> Path:
    return DATA_ROOT / f"{model}_cond_cfg_pairs60_test_multiseed_k8"


def prepare_metadata(model: str, output: Path) -> dict:
    config = get_model(model, require_checkpoint=False)
    source_metadata = json.loads((config.data / "metadata.json").read_text())
    if "base_model" in source_metadata:
        base_model = source_metadata["base_model"]
        base_model.pop("resolved_path", None)
        requested = Path(base_model.get("requested", ""))
        if requested.is_absolute():
            base_model["requested"] = requested.name
            base_model["local_model"] = True
    if "prompt_file" in source_metadata:
        source_metadata["prompt_file"] = Path(source_metadata["prompt_file"]).name
    if "pretrained_model" in source_metadata:
        pretrained = Path(source_metadata["pretrained_model"])
        if pretrained.is_absolute():
            source_metadata["pretrained_model"] = pretrained.name
            source_metadata["local_model"] = True
    metadata = {
        "format_version": 1,
        "complete": False,
        "model_family": model,
        "source_cache": config.data.name,
        "K": 8,
        "prompts": 100,
        "cfg_values": list(CFGS),
        "teacher_steps": 60,
        "seed_rule": "12345 + prompt_index + candidate_index * 1000000",
        "candidate0": "exact copy of source noise, conditioning, and targets",
        "layout": ("test/groups/group_<id>/seeds/seed_<candidate>/base.pt "
                   "and targets/cfg_<cfg>.pt"),
        "source_metadata": source_metadata,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    metadata_path = output / "metadata.json"
    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text())
        for key in ("model_family", "source_cache", "K", "cfg_values", "teacher_steps"):
            if existing[key] != metadata[key]:
                raise RuntimeError(f"Existing cache metadata differs at {key}: {metadata_path}")
        metadata = existing
    else:
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    if model == "sdxl":
        alpha_source = config.data / "alphas_cumprod.pt"
        alpha_target = output / "alphas_cumprod.pt"
        if not alpha_target.exists():
            shutil.copy2(alpha_source, alpha_target)
    return metadata


def load_teacher(model_name: str, device: torch.device, source: Path):
    if model_name == "sd15":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from cond_cfg_common import sample_latent

        sd15_package = ROOT / "trajectory_correction" / "sd15"
        sys.path.insert(0, str(sd15_package))
        from model_source import resolve_model_source
        model_id = resolve_model_source(json.loads((source / "metadata.json").read_text()))
        unet = UNet2DConditionModel.from_pretrained(
            model_id, subfolder="unet", local_files_only=False,
            torch_dtype=torch.float32,
        ).to(device).eval().requires_grad_(False)

        @torch.inference_mode()
        def sample(base: dict) -> torch.Tensor:
            noise = base["noise"].float()[None].to(device).expand(5, -1, -1, -1)
            positive = base["prompt_embeds"].float()[None].to(device).expand(5, -1, -1)
            negative = base["negative_prompt_embeds"].float()[None].to(device).expand(5, -1, -1)
            cfg = torch.tensor(CFGS, device=device, dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.float16):
                return sample_latent(unet, noise, positive, negative, cfg, 60, device).float().cpu()

        return sample

    package = ROOT / "trajectory_correction" / "sdxl"
    sys.path.insert(0, str(package))
    from generate_data import sample_teacher
    from model_source import resolve_model_source
    from schedule import build_ddim_contract

    source_metadata = json.loads((source / "metadata.json").read_text())
    model_source, revision = resolve_model_source(source_metadata["base_model"])
    unet = UNet2DConditionModel.from_pretrained(
        model_source, subfolder="unet", local_files_only=False,
        revision=revision,
        torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
    ).to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
    _, alphas, timesteps = build_ddim_contract(
        model_source, 60, device=device, local_files_only=False,
        revision=revision,
    )

    @torch.inference_mode()
    def sample(base: dict) -> torch.Tensor:
        keys = ("noise", "prompt_embeds", "negative_prompt_embeds",
                "pooled_prompt_embeds", "negative_pooled_prompt_embeds",
                "time_ids", "negative_time_ids")
        cached = {key: base[key].to(device, non_blocking=True) for key in keys}
        conditioning = {key: value.unsqueeze(0) for key, value in cached.items()
                        if key != "noise"}
        return sample_teacher(
            unet, cached["noise"].unsqueeze(0), conditioning,
            [float(value) for value in CFGS], alphas, timesteps,
        ).float().cpu()

    return sample


def make_noise(model: str, seed: int, shape: tuple[int, ...], device) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    dtype = torch.float16 if model == "sdxl" else torch.float32
    return torch.randn((1, *shape), generator=generator, device=device,
                       dtype=dtype)[0].cpu().half()


def main() -> None:
    args = arguments()
    if not 0 <= args.rank < args.world_size:
        raise ValueError("--rank must be in [0, --world-size)")
    torch.set_num_threads(2)
    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)
    config = get_model(args.model, require_checkpoint=False)
    output = args.output or default_output(args.model)
    prepare_metadata(args.model, output)
    sample_teacher = load_teacher(args.model, device, config.data)
    started, generated = time.time(), 0

    for group_id in range(args.rank, 100, args.world_size):
        source_group = config.data / "test/groups" / f"group_{group_id:06d}"
        original = torch.load(source_group / "base.pt", map_location="cpu",
                              weights_only=False)
        for candidate in range(8):
            folder = (output / "test/groups" / f"group_{group_id:06d}" / "seeds"
                      / f"seed_{candidate:02d}")
            base_path = folder / "base.pt"
            target_dir = folder / "targets"
            target_dir.mkdir(parents=True, exist_ok=True)
            seed = 12345 + int(original["prompt_index"]) + candidate * 1_000_000
            if not base_path.exists():
                base = dict(original, format_version=4, candidate_index=candidate,
                            seed=seed,
                            source="original_cache" if candidate == 0 else "generated_multiseed")
                if candidate:
                    base["noise"] = make_noise(
                        args.model, seed, tuple(original["noise"].shape), device
                    )
                atomic_save(base, base_path)
            if candidate == 0:
                for cfg in CFGS:
                    target = target_dir / f"cfg_{cfg}.pt"
                    if not target.exists():
                        shutil.copy2(source_group / "targets" / target.name, target)
                continue
            targets = [target_dir / f"cfg_{cfg}.pt" for cfg in CFGS]
            if all(path.exists() for path in targets):
                continue
            base = torch.load(base_path, map_location="cpu", weights_only=False)
            latents = sample_teacher(base)
            if not torch.isfinite(latents).all():
                raise RuntimeError(f"Non-finite teacher output: group={group_id}, candidate={candidate}")
            for cfg, latent, target in zip(CFGS, latents, targets):
                if not target.exists():
                    atomic_save({
                        "format_version": 4, "group_id": group_id,
                        "prompt_index": int(base["prompt_index"]),
                        "candidate_index": candidate, "seed": seed,
                        "cfg": float(cfg), "teacher_steps": 60,
                        "teacher_latent": latent,
                    }, target)
            generated += 1
        print(f"{args.model} rank {args.rank}: group {group_id} complete; "
              f"generated={generated}; seconds={time.time() - started:.1f}", flush=True)
    print(f"DONE {args.model} rank {args.rank}", flush=True)


if __name__ == "__main__":
    main()
