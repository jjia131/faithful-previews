"""Resolve SDXL weights without relying on paths saved on another machine."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, Any


def resolve_model_source(identity: Mapping[str, Any]) -> tuple[str, str | None]:
    """Return a local override or the recorded model ID and immutable revision."""
    override = os.environ.get("SDXL_BASE_MODEL")
    model = override or identity.get("requested") or identity.get("base_model")
    if not model:
        raise ValueError("SDXL model ID is missing; set SDXL_BASE_MODEL to a model ID or local folder")
    model = str(model)
    path = Path(model).expanduser()
    if path.is_absolute() and not path.exists():
        raise FileNotFoundError(
            f"SDXL model path does not exist: {path}. Set SDXL_BASE_MODEL to an available model."
        )
    if path.exists():
        return str(path.resolve()), None
    if identity.get("local_model") and not override:
        raise FileNotFoundError(
            "The cache was made with a local SDXL model; set SDXL_BASE_MODEL to that model folder."
        )
    if override:
        return model, None
    revision = (identity.get("snapshot_commit") or identity.get("base_model_snapshot")
                or identity.get("revision"))
    return model, revision
