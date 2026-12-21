"""Endpoint teacher-cache reader for the CFG1 Recipe objective."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data._utils.collate import default_collate


class EndpointCache:
    """Read existing SD1.5 prompt/noise/CFG/terminal-teacher pairs."""

    def __init__(self, root: str | Path, split: str):
        self.root = Path(root).expanduser()
        self.files = sorted((self.root / split / "groups").glob(
            "group_*/targets/cfg_*.pt"))
        if not self.files:
            raise RuntimeError(f"No endpoint records found below {self.root / split}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        target_path = self.files[int(index)]
        target = torch.load(target_path, map_location="cpu", weights_only=False)
        if "teacher_latent" not in target:
            raise RuntimeError(f"Missing terminal teacher_latent in {target_path}")
        base = torch.load(target_path.parents[1] / "base.pt", map_location="cpu",
                          weights_only=False)
        return (base["noise"].float(), base["prompt_embeds"].float(),
                base["negative_prompt_embeds"].float(),
                torch.as_tensor(target["cfg"], dtype=torch.float32),
                target["teacher_latent"].float())

    def batch(self, indices, device):
        values = default_collate([self[index] for index in indices])
        return tuple(value.to(device, non_blocking=True) for value in values)
