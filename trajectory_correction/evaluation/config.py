"""Portable defaults for evaluation scripts; override paths with environment variables."""
from dataclasses import dataclass
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(os.environ.get("FEWSTEP_OUTPUT", ROOT / "outputs" / "evaluation"))
DATA_ROOT = Path(os.environ.get("FEWSTEP_DATA", ROOT / "data"))
CHECKPOINT_ROOT = Path(os.environ.get("FEWSTEP_CHECKPOINTS", ROOT / "checkpoints"))

@dataclass(frozen=True)
class ModelConfig:
    name: str
    package: Path
    checkpoint: Path
    data: Path

MODELS = {
    "sd15": ModelConfig("sd15", ROOT / "trajectory_correction" / "sd15",
        Path(os.environ.get("SD15_CHECKPOINT", CHECKPOINT_ROOT / "sd15" / "sd15_final.pt")),
        Path(os.environ.get("SD15_DATA", DATA_ROOT / "sd15_cond_cfg_pairs60"))),
    "sdxl": ModelConfig("sdxl", ROOT / "trajectory_correction" / "sdxl",
        Path(os.environ.get("SDXL_CHECKPOINT", CHECKPOINT_ROOT / "sdxl" / "sdxl_final.pt")),
        Path(os.environ.get("SDXL_DATA", DATA_ROOT / "sdxl_cond_cfg_pairs60"))),
}

def get_model(name, checkpoint=None, data=None, *, require_checkpoint=True, require_data=True):
    base = MODELS[name]
    selected = ModelConfig(name, base.package, checkpoint or base.checkpoint, data or base.data)
    required = [("training package", selected.package)]
    if require_checkpoint:
        required.append(("checkpoint", selected.checkpoint))
    if require_data:
        required.append(("Teacher60 cache", selected.data))
    for label, path in required:
        if not path.exists():
            raise FileNotFoundError(f"{label} does not exist: {path}. Set the matching FEWSTEP_* path or pass an explicit CLI path.")
    return selected
