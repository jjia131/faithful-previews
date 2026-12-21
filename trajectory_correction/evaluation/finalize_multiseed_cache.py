"""Audit and index a completed SDXL or SD1.5 K=8 Teacher60 cache."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

try:
    from .config import MODELS, get_model
    from .generate_multiseed_cache import CFGS, default_output
except ImportError:
    from config import MODELS, get_model
    from generate_multiseed_cache import CFGS, default_output


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = get_model(args.model, require_checkpoint=False)
    output = args.output or default_output(args.model)
    metadata_path = output / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    rows, seen_seeds, hashes = [], set(), []
    expected_shape = (4, 128, 128) if args.model == "sdxl" else (4, 64, 64)

    for group_id in range(100):
        source_group = config.data / "test/groups" / f"group_{group_id:06d}"
        original = torch.load(source_group / "base.pt", map_location="cpu",
                              weights_only=False)
        noise_hashes = set()
        for candidate in range(8):
            relative = (Path("test/groups") / f"group_{group_id:06d}" / "seeds"
                        / f"seed_{candidate:02d}")
            base_path = output / relative / "base.pt"
            base = torch.load(base_path, map_location="cpu", weights_only=False)
            seed = 12345 + int(original["prompt_index"]) + candidate * 1_000_000
            assert base["group_id"] == group_id
            assert base["candidate_index"] == candidate and base["seed"] == seed
            assert base["prompt_index"] == original["prompt_index"]
            assert base["prompt"] == original["prompt"] and base["split"] == "test"
            assert seed not in seen_seeds
            seen_seeds.add(seed)
            assert tuple(base["noise"].shape) == expected_shape
            assert base["noise"].dtype == torch.float16 and torch.isfinite(base["noise"]).all()
            noise_hashes.add(hashlib.sha256(base["noise"].numpy().tobytes()).hexdigest())
            if candidate == 0:
                assert torch.equal(base["noise"], original["noise"])
            hashes.append({"path": str(relative / "base.pt"), "sha256": sha256(base_path)})
            for cfg in CFGS:
                target_path = output / relative / "targets" / f"cfg_{cfg}.pt"
                target = torch.load(target_path, map_location="cpu", weights_only=False)
                latent = target["teacher_latent"]
                assert target["group_id"] == group_id and float(target["cfg"]) == cfg
                assert tuple(latent.shape) == expected_shape and torch.isfinite(latent).all()
                if candidate == 0:
                    source_target = source_group / "targets" / f"cfg_{cfg}.pt"
                    assert sha256(target_path) == sha256(source_target)
                rows.append({
                    "model": args.model, "group_id": group_id,
                    "prompt_index": int(base["prompt_index"]),
                    "candidate_index": candidate, "seed": seed, "cfg": cfg,
                    "base_path": str(relative / "base.pt"),
                    "target_path": str(target_path.relative_to(output)),
                })
                hashes.append({"path": str(target_path.relative_to(output)),
                               "sha256": sha256(target_path)})
        assert len(noise_hashes) == 8

    assert len(rows) == 4_000 and len(seen_seeds) == 800 and len(hashes) == 4_800
    with (output / "index.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "checksums.json").write_text(json.dumps(hashes, indent=2) + "\n")
    audit = {
        "complete": True, "model": args.model, "prompts": 100,
        "candidates": 800, "targets": 4_000, "reused_targets": 500,
        "new_targets": 3_500, "unique_candidates_per_prompt": 8,
        "source_candidate0_exact": True,
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    metadata.update(complete=True, targets=4_000, reused_targets=500,
                    new_targets=3_500)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
