#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="${1:-${FEWSTEP_DATA:-$HERE/../../data}/sdxl_cond_cfg_pairs60}"
RUN="${2:-$HERE/runs/sdxl_three_step_embedded_cfg_lora_rank64_8192}"
CHECKPOINT_DIR="${3:-${FEWSTEP_CHECKPOINTS:-$HERE/../../checkpoints}/sdxl}"
PYTHON="${PYTHON:-python}"

[[ -d "$DATA" ]] || { echo "Missing trajectory cache: $DATA" >&2; exit 2; }
mkdir -p "$RUN" "$CHECKPOINT_DIR"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" \
PYTHONUNBUFFERED=1 \
"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=8 \
  "$HERE/train.py" \
  --data "$DATA" \
  --run "$RUN" \
  --checkpoint-dir "$CHECKPOINT_DIR" \
  --base-model stabilityai/stable-diffusion-xl-base-1.0 \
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
