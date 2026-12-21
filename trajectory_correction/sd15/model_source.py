"""Resolve the SD1.5 base model from portable checkpoint or cache metadata."""

import os
from pathlib import Path


def resolve_model_source(metadata):
    override = os.environ.get("SD15_BASE_MODEL")
    model = override or metadata.get("model") or metadata.get("pretrained_model")
    if not model:
        raise ValueError("SD1.5 base model is missing; set SD15_BASE_MODEL")
    path = Path(model).expanduser()
    if path.is_absolute() and not path.exists():
        raise FileNotFoundError(f"SD1.5 model path does not exist: {path}; set SD15_BASE_MODEL")
    if path.exists():
        return str(path.resolve())
    if metadata.get("local_model") and not override:
        raise FileNotFoundError("Set SD15_BASE_MODEL to the local model used for this cache")
    return model
