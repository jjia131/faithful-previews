"""Evaluate a supplied SD1.5/SDXL trajectory checkpoint on a prompt file."""
from __future__ import annotations
import argparse
from pathlib import Path


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=['sd15','sdxl'], required=True)
    p.add_argument('--model', help='Base model Hub ID or local directory')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--weights', choices=['ema','raw'], default='ema')
    p.add_argument('--prompts', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--candidates', type=int, default=8)
    p.add_argument('--seed', type=int, default=12345)
    p.add_argument('--cfg', type=float, default=5.)
    p.add_argument('--teacher-steps', type=int, default=60)
    p.add_argument('--perceptual', action='store_true')
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.candidates <= 0 or a.teacher_steps <= 0 or not 1 <= a.cfg <= 9:
        p.error('Positive candidate/teacher counts and CFG in [1,9] are required')
    return a


def main():
    a = arguments()
    import gc
    import os
    import sys
    import importlib
    import torch
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
    from .common import (prepare_output, read_prompts, setup, sha256, save_image,
                         save_csv, write_json, summarize, restore_parameters)
    setup()
    is_xl = a.family == 'sdxl'
    default = 'stabilityai/stable-diffusion-xl-base-1.0' if is_xl else 'stable-diffusion-v1-5/stable-diffusion-v1-5'
    model_id = a.model or default
    os.environ['SDXL_BASE_MODEL' if is_xl else 'SD15_BASE_MODEL'] = model_id
    package = Path(__file__).resolve().parents[1] / 'trajectory_correction' / a.family
    sys.path.insert(0, str(package))
    backend = importlib.import_module('eval_common')
    generation = importlib.import_module('generate_data')
    saved = backend.load_checkpoint(a.checkpoint)
    grid = tuple(saved['args']['timesteps'])
    prompts = read_prompts(a.prompts, a.limit)
    resolution = 1024 if is_xl else 512
    config = {k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()}
    config.update(model=model_id, checkpoint_sha256=sha256(a.checkpoint),
        prompt_sha256=sha256(a.prompts), steps=grid, resolution=resolution,
        seed_rule='seed + prompt_id + candidate_id * 1000000',
        note='Fresh prompt evaluation. For the original saved-cache protocol, use trajectory_correction/*/evaluate.py.')
    out = prepare_output(a.output, config)
    device = torch.device(a.device)
    dtype = torch.float16 if is_xl else torch.float32
    pipe_class = StableDiffusionXLPipeline if is_xl else StableDiffusionPipeline
    kwargs = {} if is_xl else dict(safety_checker=None, requires_safety_checker=False)
    pipe = pipe_class.from_pretrained(model_id, vae=None, torch_dtype=dtype, **kwargs).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.unet.eval().requires_grad_(False)
    if is_xl:
        from schedule import build_ddim_contract, alpha_sha256
        _, alpha, teacher_grid = build_ddim_contract(model_id, a.teacher_steps, device=device, local_files_only=False)
        expected = saved['args'].get('cache_alpha_sha256')
        if expected and expected != alpha_sha256(alpha):
            raise ValueError('Base-model scheduler does not match checkpoint alpha schedule')
    records = []
    with torch.no_grad():
        for prompt_id, prompt in enumerate(prompts):
            if is_xl:
                condition = generation.encode(pipe, prompt, '', device, resolution, resolution)
            else:
                positive, negative = generation.encode_prompt_pair(pipe, [prompt], '', device)
                condition = dict(prompt_embeds=positive, negative_prompt_embeds=negative)
            for candidate in range(a.candidates):
                seed = a.seed + prompt_id + candidate * 1_000_000
                z = torch.randn(1,4,resolution//8,resolution//8, device=device, dtype=dtype,
                    generator=torch.Generator(device=device).manual_seed(seed))
                if is_xl:
                    target = generation.sample_teacher(pipe.unet, z, condition, [a.cfg], alpha, teacher_grid)
                else:
                    target = generation.sample_latent(pipe.unet,z,condition['prompt_embeds'],
                        condition['negative_prompt_embeds'],a.cfg,a.teacher_steps,device)
                folder = out / f'images/{prompt_id:05d}/{candidate:02d}'
                folder.mkdir(parents=True)
                base = dict(prompt=prompt, prompt_id=prompt_id, candidate=candidate, seed=seed,
                    noise=z[0].cpu(), **{k:v[0].cpu() for k,v in condition.items()})
                torch.save(base, folder / 'base.pt')
                (folder / 'targets').mkdir()
                torch.save(dict(teacher_latent=target[0].cpu()), folder / f'targets/cfg_{a.cfg:g}.pt')
                records.append(dict(prompt_id=prompt_id,prompt=prompt,candidate=candidate,seed=seed,
                    teacher=str((folder/'teacher.png').relative_to(out))))
            print(f'Teacher {prompt_id+1}/{len(prompts)}', flush=True)
    del pipe
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    built = backend.build_student(saved, device)
    if is_xl:
        student = built
    else:
        student, alpha = built
    # Validate every tensor before copying, in addition to the legacy key audit.
    restore_parameters(student, saved['ema' if a.weights == 'ema' else 'student'])
    vae = backend.build_vae(saved, device)
    iqa = backend.metric_models(device) if a.perceptual else None
    rows, manifest = [], []
    for i, record in enumerate(records):
        folder = (out / record['teacher']).parent
        _, batch = backend.load_batch(folder/'base.pt', a.cfg, device)
        target = batch[-1]
        with torch.no_grad():
            target_rgb = backend.decode(vae,target)
        # Decode both endpoints with the same VAE weights and dtype, including
        # the teacher PNG used for preference scoring.
        save_image(target_rgb[0],folder/'teacher.png')
        for name, weights in [('ddim', 'baseline'), ('ours', a.weights)]:
            backend.select_weights(student,saved,weights)
            prediction = backend.infer(student, alpha, batch, grid)
            rgb = backend.decode(vae,prediction)
            values = backend.per_image_metrics(prediction,target,rgb,target_rgb,iqa)
            rows.append(dict(prompt_id=record['prompt_id'],candidate=record['candidate'],seed=record['seed'],
                method=name, **{k:float(v[0]) for k,v in values.items()}))
            save_image(rgb[0],folder/f'{name}.png')
            manifest.append(dict(**record, method=name, preview=str((folder/f'{name}.png').relative_to(out))))
        print(f'Preview {i+1}/{len(records)}', flush=True)
    save_csv(out/'per_image.csv',rows)
    write_json(out/'summary.json',summarize(rows,('mse','psnr','latent_mse','ssim','lpips')))
    write_json(out/'manifest.json',dict(records=manifest, candidate_count=a.candidates,
        preview_steps=len(grid), teacher_steps=a.teacher_steps,
        workflow_nfe=a.candidates*len(grid)+a.teacher_steps,
        full_best_of_k_nfe=a.candidates*a.teacher_steps,
        note='NFE is denoising steps per deployment pool; CFG batches two predictions per step. Offline evaluation generates all teachers.'))


if __name__ == '__main__':
    main()
