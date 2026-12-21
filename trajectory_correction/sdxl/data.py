"""Validated reader for the SDXL Teacher60 endpoint cache."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data._utils.collate import default_collate

from schedule import alpha_sha256


class EndpointCache:
    def __init__(self, root: str | Path, split: str, *, allow_incomplete: bool = False):
        self.root = Path(root).expanduser()
        self.metadata = json.loads((self.root / "metadata.json").read_text())
        if self.metadata.get("format_version") != 3:
            raise RuntimeError("Expected SDXL endpoint cache format_version=3")
        if split not in self.metadata["selected_splits"]:
            raise RuntimeError(f"Split {split!r} is absent from this cache")
        self.split = split
        self.files = sorted((self.root / split / "groups").glob(
            "group_*/targets/cfg_*.pt"))
        expected = (self.metadata["groups_per_split"][split]
                    * self.metadata["samples_per_group"])
        if not self.files:
            raise RuntimeError(f"No endpoint records found below {self.root / split}")
        if len(self.files) != expected and not allow_incomplete:
            raise RuntimeError(f"Incomplete {split} cache: found {len(self.files)}, expected {expected}")
        self.alphas = torch.load(self.root / "alphas_cumprod.pt", map_location="cpu",
                                 weights_only=True).float()
        expected_hash = self.metadata["scheduler"]["alphas_cumprod_sha256"]
        if alpha_sha256(self.alphas) != expected_hash:
            raise RuntimeError("Cache alpha table hash mismatch")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[int(index)]
        target = torch.load(path, map_location="cpu", weights_only=False)
        base = torch.load(path.parents[1] / "base.pt", map_location="cpu",
                          weights_only=False)
        group_from_path = int(path.parents[1].name.removeprefix("group_"))
        if not (base["format_version"] == target["format_version"] == 3
                and base["group_id"] == target["group_id"] == group_from_path
                and base["split"] == self.split):
            raise RuntimeError(f"Cache identity mismatch at {path}")
        cfg = float(target["cfg"])
        if cfg not in self.metadata["cfg_values"]:
            raise RuntimeError(f"Unexpected CFG {cfg} at {path}")
        values = (
            # Match the SD1.5 CFG1 Recipe reader: diffusion states and endpoint
            # targets are FP32 during student training.  The cache remains FP16
            # because those are the exact values consumed by the FP16 teacher.
            base["noise"].float(), base["prompt_embeds"], base["negative_prompt_embeds"],
            base["pooled_prompt_embeds"], base["negative_pooled_prompt_embeds"],
            base["time_ids"], base["negative_time_ids"],
            torch.tensor(cfg, dtype=torch.float32), target["teacher_latent"].float(),
        )
        if not all(torch.isfinite(value).all() for value in values):
            raise RuntimeError(f"Non-finite tensor at {path}")
        return values

    def batch(self, indices, device):
        values = default_collate([self[index] for index in indices])
        return tuple(value.to(device, non_blocking=True) for value in values)
