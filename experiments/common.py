"""Small shared utilities for reproducible, paired evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import statistics


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare_output(path, config):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f'Output directory must be empty: {path}')
    path.mkdir(parents=True, exist_ok=True)
    write_json(path / 'config.json', config)
    return path


def save_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, metrics=('mse', 'psnr')):
    result = {}
    for method in sorted({r['method'] for r in rows}):
        group = [r for r in rows if r['method'] == method]
        result[method] = {'count': len(group)}
        for key in metrics:
            if key in group[0]:
                values = [r[key] for r in group]
                result[method][key] = dict(mean=statistics.mean(values),
                    std=statistics.stdev(values) if len(values) > 1 else None)
    return result


def read_prompts(path, limit=None):
    prompts = Path(path).read_text(encoding='utf-8').splitlines()
    if limit is not None:
        if limit <= 0:
            raise ValueError('--limit must be positive')
        prompts = prompts[:limit]
    if not prompts or any(not p.strip() for p in prompts):
        raise ValueError('Provide one nonempty prompt per line')
    return prompts


def image_metrics(prediction, target, *, clamp=True):
    import torch
    a, b = (prediction.float() + 1) / 2, (target.float() + 1) / 2
    if clamp:
        a, b = a.clamp(0, 1), b.clamp(0, 1)
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('Non-finite generated image')
    mse = (a - b).square().flatten(1).mean(1)
    psnr = -10 * mse.clamp_min(1e-12).log10()
    return [dict(mse=float(m), psnr=float(p)) for m, p in zip(mse, psnr)]


def save_image(tensor, path):
    from PIL import Image
    image = ((tensor.detach().float().cpu() + 1) / 2).clamp(0, 1)
    array = (image.permute(1, 2, 0) * 255).round().byte().numpy()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def seed_noise(seeds, shape, device):
    import torch
    return torch.stack([torch.randn(*shape, generator=torch.Generator('cpu').manual_seed(s))
                        for s in seeds]).to(device)


def setup():
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_cudnn_sdp(False)


def restore_parameters(module, state):
    import torch
    parameters = {n: p for n, p in module.named_parameters() if p.requires_grad}
    if parameters.keys() != state.keys():
        raise ValueError('Checkpoint keys do not match adapter parameters')
    with torch.no_grad():
        for name, p in parameters.items():
            value = state[name]
            if p.shape != value.shape or not torch.isfinite(value).all():
                raise ValueError(f'Invalid checkpoint tensor: {name}')
            p.copy_(value)
