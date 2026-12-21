"""Launch resumable K=8 Teacher60 cache generation on multiple GPUs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

try:
    from .config import MODELS
    from .generate_multiseed_cache import default_output, prepare_metadata
except ImportError:
    from config import MODELS
    from generate_multiseed_cache import default_output, prepare_metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    gpus = [value.strip() for value in args.gpus.split(",") if value.strip()]
    if not gpus:
        raise ValueError("--gpus must not be empty")
    output = args.output or default_output(args.model)
    prepare_metadata(args.model, output)
    script = Path(__file__).with_name("generate_multiseed_cache.py")
    workers = []
    for rank, gpu in enumerate(gpus):
        log = (output / "logs" / f"rank_{rank:02d}.log").open("a")
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="2")
        command = [sys.executable, str(script), "--model", args.model,
                   "--rank", str(rank), "--world-size", str(len(gpus)),
                   "--gpu", "0", "--output", str(output)]
        process = subprocess.Popen(command, env=env, stdout=log,
                                   stderr=subprocess.STDOUT)
        workers.append((process, log))
        print(f"Started {args.model} rank={rank} physical_gpu={gpu} pid={process.pid}")
    while any(process.poll() is None for process, _ in workers):
        targets = sum(1 for _ in (output / "test").rglob("cfg_*.pt"))
        states = [process.poll() for process, _ in workers]
        print(f"{args.model}: targets={targets}/4000 workers={states}", flush=True)
        time.sleep(30)
    failures = []
    for rank, (process, log) in enumerate(workers):
        log.close()
        if process.returncode:
            failures.append((rank, process.returncode))
    if failures:
        raise RuntimeError(f"Cache workers failed: {failures}; inspect {output / 'logs'}")
    finalize = Path(__file__).with_name("finalize_multiseed_cache.py")
    subprocess.run([sys.executable, str(finalize), "--model", args.model,
                    "--output", str(output)], check=True)


if __name__ == "__main__":
    main()
