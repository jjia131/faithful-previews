"""Evaluate SDXL embedded-CFG trajectory LoRA on multiseed test cache (8 seeds/group)."""

from __future__ import annotations



import argparse
import uuid
from pathlib import Path

import torch

from eval_common import (METHODS, append_csv, build_student, build_vae, decode,
                         infer, load_batch, load_checkpoint, metric_models,
                         per_image_metrics, select_weights)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True,
                        help="Path to multiseed test cache")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cfg", type=float, default=7.0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=100)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--group-id", type=str, default=None)
    parser.add_argument("--alphas", type=Path, default=None,
                        help="Path to alphas_cumprod.pt (default: <data>/alphas_cumprod.pt)")
    args = parser.parse_args()

    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)

    saved = load_checkpoint(args.checkpoint)
    student = build_student(saved, device)
    alphas_path = args.alphas or (args.data / "alphas_cumprod.pt")
    alphas = torch.load(alphas_path, map_location="cpu", weights_only=True).float().to(device)
    vae = build_vae(saved, device)
    iqa = metric_models(device)

    groups = sorted((args.data / "test/groups").glob("group_*"))[args.start:args.end]
    if not groups:
        raise FileNotFoundError(f"No groups in [{args.start}, {args.end}) under {args.data}")

    run_id = args.run_id or uuid.uuid4().hex[:12]
    group_id = args.group_id or args.checkpoint.stem
    csv_path = args.csv or (args.output / "results.csv")
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    for group_path in groups:
        for base_path in sorted(group_path.glob("seeds/seed_*/base.pt")):
            base_data, batch = load_batch(base_path, args.cfg, device)
            reference = decode(vae, batch[-1])

            for method in METHODS:
                select_weights(student, saved, method)
                terminal = infer(student, alphas, batch, saved["args"]["timesteps"])
                image = decode(vae, terminal)
                mets = per_image_metrics(terminal, batch[-1], image, reference, iqa=iqa)

                rows.append({
                    "run_id": run_id,
                    "experiment_group": group_id,
                    "model": "sdxl",
                    "checkpoint": str(args.checkpoint.resolve()),
                    "update": int(saved["update"]),
                    "group": int(base_data["group_id"]),
                    "prompt_index": int(base_data["prompt_index"]),
                    "candidate_index": int(base_data["candidate_index"]),
                    "seed": int(base_data["seed"]),
                    "cfg": args.cfg,
                    "method": method,
                    **{k: float(v[0].cpu()) for k, v in mets.items()},
                })
        print(f"sdxl cfg={args.cfg:g}: {group_path.name} done", flush=True)

    append_csv(csv_path, rows)
    print(f"Appended {len(rows)} rows to {csv_path}")


if __name__ == "__main__":
    main()
