"""Oracle reconstruction, learned input correction, and cross-step evaluation."""
from __future__ import annotations
import argparse
from pathlib import Path


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', choices=['oracle', 'input'], required=True)
    p.add_argument('--dataset', choices=['church', 'celebahq', 'bedroom'], required=True)
    p.add_argument('--model', required=True, help='Diffusers UNet2DModel directory or Hub ID')
    p.add_argument('--checkpoint', type=Path, help='Trained input corrector; required for input')
    p.add_argument('--corrector', choices=['resunet', 'resunet_attn'])
    p.add_argument('--steps', type=int, nargs='+', default=[3])
    p.add_argument('--rescale-exponent', type=float, default=2.)
    p.add_argument('--teacher-steps', type=int, default=20)
    p.add_argument('--count', type=int, default=100)
    p.add_argument('--seed', type=int, default=20260922)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--updates', type=int, default=200)
    p.add_argument('--lr', type=float, default=.03)
    p.add_argument('--perceptual', action='store_true', help='Also evaluate LPIPS-VGG and SSIM')
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if min(a.count, a.batch_size, *a.steps) <= 0 or max(a.steps) > 1000:
        p.error('Counts and step counts must be positive; steps <= 1000')
    if a.experiment == 'input' and a.checkpoint is None:
        p.error('--checkpoint is required for input correction')
    if a.experiment == 'oracle' and (a.steps != [3] or a.updates <= 0 or a.lr <= 0):
        p.error('Oracle uses --steps 3 and positive --updates / --lr')
    return a


def main():
    a = arguments()
    import numpy as np
    import torch
    from diffusers import UNet2DModel, DPMSolverMultistepScheduler
    from noise_correction.core import alphas, timesteps, ddim, correct, load_corrector, optimize_noise
    from .common import setup, prepare_output, sha256, write_json, save_csv, summarize, image_metrics, save_image, seed_noise
    setup()
    teacher_steps = a.teacher_steps
    offset = 1
    teacher_grid = timesteps(teacher_steps, offset)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    config.update(teacher_grid=teacher_grid, dtype='float32',
        noise_generation='independent CPU FP32 Gaussian per seed',
        checkpoint_sha256=sha256(a.checkpoint) if a.checkpoint else None)
    out = prepare_output(a.output, config)
    model = UNet2DModel.from_pretrained(a.model, torch_dtype=torch.float32).to(a.device).eval().requires_grad_(False)
    resolution = model.config.sample_size
    shape = (model.config.in_channels, resolution, resolution)
    alpha = alphas()
    corrector = None
    if a.experiment == 'input':
        kind = a.corrector or dict(church='resunet', celebahq='resunet_attn').get(a.dataset)
        if kind is None:
            raise ValueError('Specify --corrector for this dataset')
        corrector = load_corrector(kind, a.checkpoint).to(a.device)
    perceptual = None
    if a.perceptual:
        import lpips
        from skimage.metrics import structural_similarity
        perceptual = lpips.LPIPS(net='vgg').to(a.device).eval()
    dpm = DPMSolverMultistepScheduler(num_train_timesteps=1000, trained_betas=np.linspace(.0001, .02, 1000),
        prediction_type='epsilon', solver_order=2, algorithm_type='dpmsolver++', solver_type='midpoint',
        lower_order_final=True, timestep_spacing='linspace', final_sigmas_type='zero', thresholding=False)
    dpm.alphas_cumprod = alpha.clone()
    dpm.alpha_t, dpm.sigma_t = alpha.sqrt(), (1 - alpha).sqrt()
    dpm.lambda_t = dpm.alpha_t.log() - dpm.sigma_t.log()
    rows = []
    for start in range(0, a.count, a.batch_size):
        seeds = list(range(a.seed + start, a.seed + min(start + a.batch_size, a.count)))
        z = seed_noise(seeds, shape, a.device)
        with torch.no_grad():
            target = ddim(model, z, alpha, teacher_grid)
            outputs = {'ddim3': ddim(model, z, alpha, (666, 333, 0))}
            if corrector is not None:
                outputs['ddim4'] = ddim(model, z, alpha, timesteps(4, offset))
                dpm.set_timesteps(4, device=a.device)
                x = z.clone()
                for t in dpm.timesteps:
                    epsilon = model(dpm.scale_model_input(x, t), t).sample
                    x = dpm.step(epsilon, t, x).prev_sample
                outputs['dpmpp4'] = x
                delta = corrector(z).float()
                for steps in a.steps:
                    scale = (3 / steps) ** a.rescale_exponent
                    initial = correct(z, delta, scale)
                    outputs[f'input{steps}'] = ddim(model, initial, alpha, timesteps(steps))
                    if steps != 3:
                        outputs[f'raw{steps}'] = ddim(model, z, alpha, timesteps(steps))
        if a.experiment == 'oracle':
            best = optimize_noise(model, z, target, alpha, (666,333,0), a.updates, a.lr)
            with torch.no_grad():
                outputs['oracle3'] = ddim(model, best, alpha, (666,333,0))
            torch.save(dict(seeds=seeds, optimized_noise=best.cpu()), out / f'oracle_noise_{start:05d}.pt')
        for method, prediction in outputs.items():
            metrics = image_metrics(prediction, target)
            if perceptual is not None:
                with torch.no_grad():
                    values = perceptual(prediction.clamp(-1,1), target.clamp(-1,1)).flatten().tolist()
                for i, entry in enumerate(metrics):
                    x, y = [((v[i].detach().cpu().float()+1)/2).clamp(0,1).permute(1,2,0).numpy() for v in (prediction,target)]
                    entry.update(lpips=values[i], ssim=float(structural_similarity(x,y,channel_axis=2,data_range=1.,
                        gaussian_weights=True,sigma=1.5,win_size=11,use_sample_covariance=False)))
            rows.extend(dict(seed=s, method=method, **m) for s,m in zip(seeds, metrics))
            if start == 0:
                save_image(prediction[0], out / f'{method}.png')
        if start == 0:
            save_image(target[0], out / 'teacher.png')
        save_csv(out / 'per_image.csv', rows)
        print(f'{min(start + a.batch_size, a.count)}/{a.count} images', flush=True)
    write_json(out / 'summary.json', summarize(rows, ('mse','psnr','lpips','ssim')))


if __name__ == '__main__':
    main()
