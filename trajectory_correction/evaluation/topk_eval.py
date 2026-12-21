"""Top-K=8 seed-ranking evaluation for trajectory LoRA checkpoints.

Each prompt's three-step baseline/raw/EMA rankings are compared with its
cached Teacher60 ranking using the same metrics and statistics as
ckpt_evaluation/topk_eval.py.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import kendalltau, spearmanr
import torch

try:
    from .config import MODELS, OUTPUT, ROOT, get_model
    from .generate_multiseed_cache import default_output
except ImportError:
    from config import MODELS, OUTPUT, ROOT, get_model
    from generate_multiseed_cache import default_output


METHODS = ("baseline", "raw", "ema")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty result: {path}")
    with path.open("w", newline="") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def to_pil(rgb: torch.Tensor) -> Image.Image:
    pixels = ((rgb[0].float().clamp(-1, 1) + 1.0) * 127.5).round()
    return Image.fromarray(pixels.byte().permute(1, 2, 0).cpu().numpy(), mode="RGB")


def load_scorer(device: torch.device):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from metrics import MetricSet
    return MetricSet(device)


def load_backend(model: str):
    package = get_model(model, require_checkpoint=False, require_data=False).package
    sys.path.insert(0, str(package))
    return importlib.import_module("eval_common")


def make_batch(model: str, base_path: Path, cfg: float,
               device: torch.device) -> tuple:
    base = torch.load(base_path, map_location="cpu", weights_only=False)
    target = torch.load(base_path.parent / "targets" / f"cfg_{cfg:g}.pt",
                        map_location="cpu", weights_only=False)
    if model == "sd15":
        values = (base["noise"].float(), base["prompt_embeds"].float(),
                  base["negative_prompt_embeds"].float(),
                  torch.tensor(float(cfg), dtype=torch.float32),
                  target["teacher_latent"].float())
    else:
        values = (base["noise"].float(), base["prompt_embeds"],
                  base["negative_prompt_embeds"], base["pooled_prompt_embeds"],
                  base["negative_pooled_prompt_embeds"], base["time_ids"],
                  base["negative_time_ids"],
                  torch.tensor(float(cfg), dtype=torch.float32),
                  target["teacher_latent"].float())
    return tuple(value.unsqueeze(0).to(device) for value in values)


def report(rows: list[dict], model: str, method: str, score: str,
           cfg: float) -> dict:
    values = []
    groups = sorted({int(row["group"]) for row in rows})
    for group in groups:
        part = sorted((row for row in rows
                       if int(row["group"]) == group and row["method"] == method),
                      key=lambda row: int(row["candidate_index"]))
        if len(part) != 8:
            raise ValueError(f"Expected 8 candidates for group {group}/{method}, got {len(part)}")
        preview = np.asarray([float(row[f"preview_{score}"]) for row in part])
        final = np.asarray([float(row[f"final_{score}"]) for row in part])
        values.append((spearmanr(preview, final).statistic,
                       kendalltau(preview, final).statistic,
                       int(preview.argmax() == final.argmax()),
                       final[preview.argmax()], final.max()))
    data = np.asarray(values, dtype=float)
    result = {
        "model": model, "method": method, "score": score, "cfg": cfg,
        "K": 8, "n": len(data),
        "spearman": float(np.nanmean(data[:, 0])),
        "kendall": float(np.nanmean(data[:, 1])),
        "top1": float(data[:, 2].mean()),
        "selected_score": float(data[:, 3].mean()),
        "oracle_score": float(data[:, 4].mean()),
        "selection_regret": float((data[:, 4] - data[:, 3]).mean()),
    }
    print(f"{model}/{method}/{score}/cfg={cfg:g}: n={result['n']} "
          f"Spearman={result['spearman']:.4f} Kendall={result['kendall']:.4f} "
          f"top1={result['top1']:.4f} regret={result['selection_regret']:.4f}")
    return result


def merge(args: argparse.Namespace) -> None:
    pattern = f"{args.model}_cfg-{args.cfg:g}_*.csv"
    shards = sorted(args.output.glob(pattern))
    shards = [path for path in shards if path.stem.rsplit("_", 1)[-1].count("-") == 1]
    if not shards:
        raise FileNotFoundError(f"No shards matching {pattern} in {args.output}")
    rows = [row for path in shards for row in read_csv(path)]
    keyed = {(row["group"], row["candidate_index"], row["method"]): row for row in rows}
    merged = list(keyed.values())
    expected = 100 * 8 * len(METHODS)
    if len(merged) != expected:
        raise ValueError(f"Expected {expected} unique merged rows, found {len(merged)}")
    merged.sort(key=lambda row: (int(row["group"]), int(row["candidate_index"]),
                                 METHODS.index(row["method"])))
    target = args.output / f"{args.model}_cfg-{args.cfg:g}.csv"
    write_csv(target, merged)
    score_names = sorted(key.removeprefix("final_") for key in merged[0]
                         if key.startswith("final_"))
    results = [report(merged, args.model, method, score, args.cfg)
               for method in METHODS for score in score_names]
    summary_path = args.output / "summary.csv"
    existing = read_csv(summary_path) if summary_path.exists() else []
    keys = {(row["model"], row["method"], row["score"], str(row["cfg"]))
            for row in results}
    existing = [row for row in existing
                if (row.get("model"), row.get("method"), row.get("score"),
                    row.get("cfg")) not in keys]
    write_csv(summary_path, existing + results)
    print(f"Merged {len(merged)} rows from {len(shards)} shards into {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--cfg", type=float, default=3,
                        choices=(1, 3, 5, 7, 9))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=100)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scores", nargs="+", default=[])
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    args.data = args.data or default_output(args.model)
    args.output = args.output or OUTPUT / "topk"
    args.output.mkdir(parents=True, exist_ok=True)
    if args.merge:
        merge(args)
        return
    metadata = __import__("json").loads((args.data / "metadata.json").read_text())
    if not metadata.get("complete"):
        raise RuntimeError(f"Multiseed cache is not finalized: {args.data}")
    config = get_model(args.model, args.checkpoint, args.data)
    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)
    scorer = load_scorer(device)
    scores = args.scores or [name for name, available in scorer.available.items() if available]
    if not scores:
        raise RuntimeError("No requested ranking metric is available")
    unavailable = [score for score in scores if not scorer.available.get(score)]
    if unavailable:
        raise RuntimeError(f"Requested metrics unavailable: {unavailable}")
    backend = load_backend(args.model)
    saved = backend.load_checkpoint(config.checkpoint)
    if args.model == "sd15":
        student, alphas = backend.build_student(saved, device)
    else:
        student = backend.build_student(saved, device)
        alphas = torch.load(args.data / "alphas_cumprod.pt", map_location="cpu",
                            weights_only=True).float().to(device)
        expected = saved["args"].get("cache_alpha_sha256")
        actual = metadata["source_metadata"]["scheduler"]["alphas_cumprod_sha256"]
        if expected != actual:
            raise ValueError(f"Checkpoint/cache alpha mismatch: {expected} != {actual}")
    vae = backend.build_vae(saved, device)
    groups = sorted((args.data / "test/groups").glob("group_*"))[args.start:args.end]
    if not groups:
        raise FileNotFoundError(f"No groups in [{args.start}, {args.end}) under {args.data}")
    rows = []
    for group_path in groups:
        for base_path in sorted(group_path.glob("seeds/seed_*/base.pt")):
            base = torch.load(base_path, map_location="cpu", weights_only=False)
            batch = make_batch(args.model, base_path, args.cfg, device)
            teacher_rgb = backend.decode(vae, batch[-1])
            final = scorer.score(to_pil(teacher_rgb), base["prompt"])
            for method in METHODS:
                backend.select_weights(student, saved, method)
                terminal = backend.infer(student, alphas, batch, saved["args"]["timesteps"])
                preview = scorer.score(to_pil(backend.decode(vae, terminal)), base["prompt"])
                missing = [score for score in scores
                           if score not in final or score not in preview]
                if missing:
                    raise RuntimeError(f"Metric scoring failed for {missing} at {base_path}")
                row = {
                    "model": args.model, "group": int(base["group_id"]),
                    "prompt_index": int(base["prompt_index"]),
                    "candidate_index": int(base["candidate_index"]),
                    "seed": int(base["seed"]), "cfg": args.cfg,
                    "method": method,
                }
                row.update({f"final_{score}": final[score] for score in scores})
                row.update({f"preview_{score}": preview[score] for score in scores})
                rows.append(row)
        print(f"{args.model} cfg={args.cfg:g}: group {group_path.name} complete", flush=True)
    write_csv(args.output / f"{args.model}_cfg-{args.cfg:g}_{args.start}-{args.end}.csv", rows)
    for method in METHODS:
        for score in scores:
            report(rows, args.model, method, score, args.cfg)


if __name__ == "__main__":
    main()
