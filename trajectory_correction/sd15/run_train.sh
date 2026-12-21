#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Optional positional overrides:
#   1: trajectory cache
#   2: run directory (logs/config and checkpoint symlinks)
#   3: physical checkpoint directory
DATA="${1:-${FEWSTEP_DATA:-$HERE/../../data}/sd15_cond_cfg_pairs60}"
RUN="${2:-$HERE/runs/sd15_three_step_embedded_cfg_lora_rank64_8192}"
CHECKPOINT_DIR="${3:-${FEWSTEP_CHECKPOINTS:-$HERE/../../checkpoints}/sd15}"
PYTHON="${PYTHON:-python}"

if [[ ! -d "$DATA" ]]; then
  echo "Trajectory cache does not exist: $DATA" >&2
  exit 2
fi

mkdir -p "$RUN" "$CHECKPOINT_DIR"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" \
PYTHONUNBUFFERED=1 \
"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=8 "$HERE/train.py" \
  --data "$DATA" \
  --run "$RUN" \
  --checkpoint-dir "$CHECKPOINT_DIR" \
  --model stable-diffusion-v1-5/stable-diffusion-v1-5 \
  --updates 8192 \
  --global-batch 16 \
  --microbatch 2 \
  --timesteps 666 333 0 \
  --rank 64 \
  --alpha 64 \
  --lr 1e-5 \
  --lr-horizon 8192 \
  --grad-clip 5 \
  --ema-decay 0.99 \
  --save-every 1024 \
  2>&1 | tee -a "$CHECKPOINT_DIR/train.log"
