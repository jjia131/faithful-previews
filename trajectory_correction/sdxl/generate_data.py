"""Generate reproducible SDXL Teacher60 endpoint pairs for CFG 1/3/5/7/9."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from diffusers import StableDiffusionXLPipeline, __version__ as diffusers_version
from huggingface_hub import hf_hub_download
from tqdm import tqdm

from schedule import (alpha_sha256, build_ddim_contract, contract_metadata,
                      ddim_update)


CFG_VALUES = (1.0, 3.0, 5.0, 7.0, 9.0)
GROUP_SPLITS = {"train": (0, 4_000), "test": (21_000, 21_100)}
CACHE_FORMAT = 3


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", "--model", dest="base_model", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--revision")
    parser.add_argument("--prompt-file", "--prompts", dest="prompt_file", type=Path, required=True)
    parser.add_argument("--output-dir", "--output", dest="output_dir", type=Path, required=True)
    parser.add_argument("--teacher-steps", "--steps", dest="teacher_steps", type=int, default=60)
    parser.add_argument("--cfg-values", type=float, nargs="+", default=list(CFG_VALUES))
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--splits", "--split", dest="splits", nargs="+", choices=tuple(GROUP_SPLITS),
                        default=list(GROUP_SPLITS))
    parser.add_argument("--rank", type=int)
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-groups-per-rank", type=int,
                        help="Smoke-test limiter; omit for the complete cache")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--local-files-only", dest="allow_download", action="store_false",
                        help="Require all model files to be cached locally")
    parser.add_argument("--allow-download", dest="allow_download", action="store_true",
                        help="Download missing model files (the default)")
    parser.set_defaults(allow_download=True)
    return parser.parse_args()


def read_prompts(path: Path) -> list[str]:
    with path.expanduser().open(encoding="utf-8") as handle:
        prompts = [line.rstrip("\r\n") for line in handle]
    if len(prompts) < 25_100:
        raise ValueError(f"Expected at least 25,100 prompts, found {len(prompts)}")
    return prompts


def cfg_label(value: float) -> str:
    value = float(value)
    return str(int(value)) if value.is_integer() else f"{value:g}"


def atomic_torch_save(value, destination: Path):
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(destination)


def atomic_json(value, destination: Path):
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(destination)


def resolve_model_identity(model: str, revision: str | None, local_only: bool) -> dict:
    local = Path(model).expanduser()
    if local.exists():
        return {"requested": local.name, "local_model": True,
                "revision": None, "snapshot_commit": None}
    index = Path(hf_hub_download(model, "model_index.json", revision=revision,
                                 local_files_only=local_only))
    parts = index.parts
    commit = parts[parts.index("snapshots") + 1] if "snapshots" in parts else None
    return {"requested": model, "local_model": False,
            "revision": revision, "snapshot_commit": commit}


@torch.inference_mode()
def encode(pipe, prompt: str, negative_prompt: str, device: torch.device,
           height: int, width: int) -> dict[str, torch.Tensor]:
    positive, negative, pooled, negative_pooled = pipe.encode_prompt(
        prompt=[prompt], prompt_2=None, device=device, num_images_per_prompt=1,
        do_classifier_free_guidance=True, negative_prompt=[negative_prompt],
        negative_prompt_2=None,
    )
    projection_dim = int(pipe.text_encoder_2.config.projection_dim)
    time_ids = pipe._get_add_time_ids(
        (height, width), (0, 0), (height, width), dtype=positive.dtype,
        text_encoder_projection_dim=projection_dim,
    ).to(device)
    return {
        "prompt_embeds": positive,
        "negative_prompt_embeds": negative,
        "pooled_prompt_embeds": pooled,
        "negative_pooled_prompt_embeds": negative_pooled,
        "time_ids": time_ids,
        "negative_time_ids": time_ids.clone(),
    }


@torch.inference_mode()
def sample_teacher(unet, noise: torch.Tensor, conditioning: dict[str, torch.Tensor],
                   cfg_values: list[float], alphas: torch.Tensor,
                   timesteps: torch.Tensor) -> torch.Tensor:
    count = len(cfg_values)
    state = noise.expand(count, -1, -1, -1).clone()
    cfg = torch.tensor(cfg_values, device=state.device, dtype=torch.float32)
    positive = conditioning["prompt_embeds"].expand(count, -1, -1)
    negative = conditioning["negative_prompt_embeds"].expand(count, -1, -1)
    pooled = conditioning["pooled_prompt_embeds"].expand(count, -1)
    negative_pooled = conditioning["negative_pooled_prompt_embeds"].expand(count, -1)
    time_ids = conditioning["time_ids"].expand(count, -1)
    negative_time_ids = conditioning["negative_time_ids"].expand(count, -1)
    text = torch.cat((negative, positive), dim=0).to(dtype=unet.dtype)
    added = {
        "text_embeds": torch.cat((negative_pooled, pooled), dim=0).to(dtype=unet.dtype),
        "time_ids": torch.cat((negative_time_ids, time_ids), dim=0).to(dtype=unet.dtype),
    }
    for position, timestep_tensor in enumerate(timesteps):
        timestep = int(timestep_tensor)
        model_input = torch.cat((state, state), dim=0)
        predicted = unet(
            model_input, timestep, encoder_hidden_states=text,
            added_cond_kwargs=added, return_dict=False,
        )[0]
        epsilon_u, epsilon_c = predicted.chunk(2)
        epsilon = epsilon_u + cfg.reshape(-1, 1, 1, 1).to(epsilon_u.dtype) * (
            epsilon_c - epsilon_u
        )
        if position + 1 < len(timesteps):
            alpha_next = alphas[int(timesteps[position + 1])]
        else:
            alpha_next = torch.ones((), device=alphas.device)
        state = ddim_update(state, epsilon, alphas[timestep], alpha_next)
    return state


def load_base(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    keys = ("noise", "prompt_embeds", "negative_prompt_embeds",
            "pooled_prompt_embeds", "negative_pooled_prompt_embeds",
            "time_ids", "negative_time_ids")
    missing = set(keys) - set(saved)
    if missing:
        raise RuntimeError(f"Incomplete SDXL base record {path}: {sorted(missing)}")
    return {key: saved[key].to(device, non_blocking=True) for key in keys}


def main():
    args = arguments()
    if len(set(args.cfg_values)) != len(args.cfg_values):
        raise ValueError("CFG values must be unique")
    if args.height % 8 or args.width % 8:
        raise ValueError("SDXL height and width must be divisible by 8")
    distributed = "RANK" in os.environ
    if distributed:
        rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank = 0 if args.rank is None else args.rank
        world = 1 if args.world_size is None else args.world_size
        local_rank = args.gpu
    if not 0 <= rank < world:
        raise ValueError("rank must be in [0, world_size)")
    device_index = 0 if distributed and torch.cuda.device_count() == 1 else local_rank
    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)
    if distributed:
        dist.init_process_group("nccl", device_id=device)
    torch.backends.cuda.matmul.allow_tf32 = True

    root = args.output_dir.expanduser()
    prompt_path = args.prompt_file.expanduser().resolve()
    prompts = read_prompts(prompt_path)
    selected_splits = tuple(dict.fromkeys(args.splits))
    local_only = not args.allow_download
    identity = resolve_model_identity(args.base_model, args.revision, local_only)
    local_model = Path(args.base_model).expanduser()
    model_source = str(local_model.resolve()) if local_model.exists() else args.base_model
    model_revision = None if local_model.exists() else identity["snapshot_commit"] or args.revision
    ddim, alphas, teacher_timesteps = build_ddim_contract(
        model_source, args.teacher_steps, device=device,
        local_files_only=local_only, revision=model_revision,
    )
    metadata = {
        "format_version": CACHE_FORMAT,
        "layout": "<split>/groups/group_<local_id>/base.pt + targets/cfg_<value>.pt",
        "base_model": identity,
        "diffusers_version": diffusers_version,
        "prompt_file": prompt_path.name,
        "prompt_sha256": hashlib.sha256(prompt_path.read_bytes()).hexdigest(),
        "negative_prompt": args.negative_prompt,
        "seed": args.seed,
        "height": args.height,
        "width": args.width,
        "latent_shape": [4, args.height // 8, args.width // 8],
        "storage_dtype": "float16 (identical to teacher inputs)",
        "teacher_steps": args.teacher_steps,
        "cfg_values": [float(x) for x in args.cfg_values],
        "selected_splits": list(selected_splits),
        "group_splits": {key: list(GROUP_SPLITS[key]) for key in selected_splits},
        "groups_per_split": {key: GROUP_SPLITS[key][1] - GROUP_SPLITS[key][0]
                             for key in selected_splits},
        "samples_per_group": len(args.cfg_values),
        "training_samples": ((GROUP_SPLITS["train"][1] - GROUP_SPLITS["train"][0])
                             * len(args.cfg_values)),
        "conditioning": {
            "prompt_2": "same as prompt",
            "clip_skip": None,
            "original_size": [args.height, args.width],
            "crop_top_left": [0, 0],
            "target_size": [args.height, args.width],
            "force_zeros_for_empty_negative": False,
        },
        "scheduler": contract_metadata(ddim, alphas, teacher_timesteps),
    }
    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        for split in selected_splits:
            (root / split / "groups").mkdir(parents=True, exist_ok=True)
        metadata_path = root / "metadata.json"
        if metadata_path.exists() and not args.overwrite:
            existing = json.loads(metadata_path.read_text())
            if existing != metadata:
                raise RuntimeError("Existing cache metadata differs; use a new output directory")
        else:
            atomic_json(metadata, metadata_path)
        alpha_path = root / "alphas_cumprod.pt"
        if alpha_path.exists() and not args.overwrite:
            existing_alphas = torch.load(alpha_path, map_location="cpu", weights_only=True)
            if alpha_sha256(existing_alphas) != metadata["scheduler"]["alphas_cumprod_sha256"]:
                raise RuntimeError("Existing cache alpha table differs")
        else:
            atomic_torch_save(alphas.cpu(), alpha_path)
    if distributed:
        dist.barrier(device_ids=[device_index])

    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_source, torch_dtype=torch.float16, variant="fp16",
        use_safetensors=True, local_files_only=local_only,
        revision=model_revision, add_watermarker=False,
    ).to(device)
    for module in (pipe.unet, pipe.vae, pipe.text_encoder, pipe.text_encoder_2):
        module.eval().requires_grad_(False)
    pipe.unet.to(memory_format=torch.channels_last)

    assigned = []
    for split in selected_splits:
        start, end = GROUP_SPLITS[split]
        assigned.extend((split, prompt_index, prompt_index - start)
                        for prompt_index in range(start, end)
                        if (prompt_index - start) % world == rank)
    if args.max_groups_per_rank is not None:
        assigned = assigned[:args.max_groups_per_rank]

    for split, prompt_index, group_id in tqdm(assigned, desc=f"SDXL cache rank {rank}"):
        group_dir = root / split / "groups" / f"group_{group_id:06d}"
        target_dir = group_dir / "targets"
        target_dir.mkdir(parents=True, exist_ok=True)
        base_path = group_dir / "base.pt"
        targets = [target_dir / f"cfg_{cfg_label(value)}.pt" for value in args.cfg_values]
        if base_path.exists() and all(path.exists() for path in targets) and not args.overwrite:
            continue
        if not base_path.exists() or args.overwrite:
            encoded = encode(pipe, prompts[prompt_index], args.negative_prompt, device,
                             args.height, args.width)
            generator = torch.Generator(device=device).manual_seed(args.seed + prompt_index)
            noise = torch.randn(
                (1, 4, args.height // 8, args.width // 8), generator=generator,
                device=device, dtype=torch.float16,
            )
            base = {
                "format_version": CACHE_FORMAT,
                "group_id": group_id,
                "prompt": prompts[prompt_index],
                "prompt_index": prompt_index,
                "split": split,
                "noise": noise[0].cpu(),
                **{key: value[0].cpu() for key, value in encoded.items()},
            }
            atomic_torch_save(base, base_path)
        cached = load_base(base_path, device)
        conditioning = {key: value.unsqueeze(0) for key, value in cached.items()
                        if key != "noise"}
        teacher = sample_teacher(
            pipe.unet, cached["noise"].unsqueeze(0), conditioning,
            [float(x) for x in args.cfg_values], alphas, teacher_timesteps,
        )
        for target_path, cfg_value, latent in zip(targets, args.cfg_values, teacher):
            if target_path.exists() and not args.overwrite:
                continue
            atomic_torch_save({
                "format_version": CACHE_FORMAT,
                "group_id": group_id,
                "cfg": float(cfg_value),
                "teacher_latent": latent.cpu(),
            }, target_path)

    if distributed:
        # Do not add a final collective here.  Cache records are independent and
        # torchrun already waits for every worker to exit.  On heterogeneous GPUs
        # a fast rank can finish more than NCCL's watchdog timeout before a slow
        # rank; a final barrier would then abort an otherwise successful run.
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
