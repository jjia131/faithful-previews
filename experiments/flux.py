"""Four-step FLUX previews paired with the original 28-step reference sampler."""
from __future__ import annotations
import argparse
from pathlib import Path


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='black-forest-labs/FLUX.1-dev')
    p.add_argument('--revision')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--prompts', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--candidates', type=int, default=8)
    p.add_argument('--seed', type=int, default=12345)
    p.add_argument('--resolution', type=int, default=512)
    p.add_argument('--rank', type=int, default=64)
    p.add_argument('--distilled-lora', help='Optional released FLUX LoRA file/directory or Hub ID (e.g. TDD)')
    p.add_argument('--distilled-weight-name', help='Filename when the LoRA source contains multiple weights')
    p.add_argument('--distilled-guidance', type=float, default=3.5)
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.candidates <= 0 or a.rank <= 0 or a.resolution <= 0 or a.resolution % 16:
        p.error('Positive candidates/rank and a positive resolution divisible by 16 are required')
    return a


def rollout(step, initial, condition, nodes):
    x = initial
    for i, (t, t_next) in enumerate(zip(nodes, nodes[1:])):
        x = step(x, t, t_next, condition, i)
    return x


def checkpoint_state(payload):
    """Selected best.pt stores its selected raw/EMA variant directly in state."""
    state = payload.get('state')
    if not isinstance(state, dict):
        raise ValueError('FLUX checkpoint must contain a named adapter state dict under state')
    if 'optimizer' in payload:
        raise ValueError('Use the selected best.pt or an exported state checkpoint, not a resume checkpoint')
    return state


def main():
    a = arguments()
    import gc
    import torch
    from diffusers import FluxPipeline
    from trajectory_correction.flux1_dev.backend import (Student, load_transformer, load_decode,
        schedule, teacher_step, noise, model_kwargs, MODEL_REVISIONS)
    from .common import (setup, prepare_output, read_prompts, sha256, restore_parameters,
        image_metrics, save_image, save_csv, write_json, summarize)
    setup()
    prompts = read_prompts(a.prompts, a.limit)
    revision = a.revision or (None if Path(a.model).exists() else MODEL_REVISIONS.get(a.model))
    cfg = dict(model_id=a.model, revision=revision, resolution=a.resolution, guidance=3.5)
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(revision=revision, checkpoint_sha256=sha256(a.checkpoint), prompt_sha256=sha256(a.prompts),
        teacher_steps=28, preview_steps=4, teacher_guidance=3.5, student_guidance=1.,
        true_cfg_scale=1., max_sequence_length=256,
        teacher_arithmetic='BF16 native Euler', student_arithmetic='FP32 states, BF16 backbone, FP32 adapters',
        seed_rule='seed + prompt_id * candidates + candidate_id',
        reconstruction='Continuous decoded RGB in nominal [0,1], without clamping/quantization')
    out = prepare_output(a.output, config)
    # Keep the T5 encoder and the denoiser in separate phases to reduce peak memory.
    encoder = FluxPipeline.from_pretrained(a.model, transformer=None, vae=None,
        torch_dtype=torch.bfloat16, **model_kwargs(cfg)).to(a.device)
    (out/'conditions').mkdir()
    with torch.no_grad():
        for i,prompt in enumerate(prompts):
            tokens, pooled, _ = encoder.encode_prompt(prompt=prompt, prompt_2=None,
                device=a.device, num_images_per_prompt=1, max_sequence_length=256)
            torch.save((tokens.cpu(),pooled.cpu()),out/f'conditions/{i:05d}.pt')
    del encoder
    gc.collect()
    if str(a.device).startswith('cuda'):
        torch.cuda.empty_cache()
    net = load_transformer(cfg,a.device)
    student = Student(net,a.resolution,1.,rank=a.rank,steps=4).eval()
    saved = torch.load(a.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    protocol = saved.get('config',{}).get('protocol',{})
    if protocol and protocol.get('rank',a.rank) != a.rank:
        raise ValueError('--rank differs from checkpoint protocol')
    restore_parameters(student,checkpoint_state(saved))
    del saved
    if a.distilled_lora:
        kw = dict(weight_name=a.distilled_weight_name) if a.distilled_weight_name else {}
        state = FluxPipeline.lora_state_dict(a.distilled_lora, **kw)
        # This loader handles the transformer. prefix of released Diffusers LoRAs.
        FluxPipeline.load_lora_into_transformer(state, network_alphas=None,
            transformer=net, adapter_name='distilled')
    decode = load_decode(cfg,a.device)
    teacher_nodes = schedule(cfg,28,a.device).sigmas
    student_nodes = schedule(cfg,4,a.device).sigmas
    write_json(out/'schedule.json',dict(teacher=teacher_nodes.tolist(),student=student_nodes.tolist()))
    rows, manifest = [], []
    with torch.no_grad():
        for prompt_id,prompt in enumerate(prompts):
            condition = tuple(x.to(a.device) for x in torch.load(out/f'conditions/{prompt_id:05d}.pt',weights_only=True))
            for candidate in range(a.candidates):
                seed = a.seed + prompt_id*a.candidates + candidate
                z = noise([seed],a.resolution).to(a.device)
                net.disable_adapters()
                teacher = rollout(teacher_step(net,cfg),z,condition,teacher_nodes)
                target = decode(teacher).float()
                # Raw Euler uses the same student guidance but native BF16 arithmetic.
                raw = rollout(teacher_step(net,dict(cfg,guidance=1.)),z,condition,student_nodes)
                outputs = {'euler4':raw}
                net.enable_adapters()
                outputs['ours'] = rollout(student,z,condition,student_nodes)
                if a.distilled_lora:
                    net.set_adapter('distilled')
                    outputs['distilled4'] = rollout(teacher_step(net,dict(cfg,guidance=a.distilled_guidance)),
                        z,condition,student_nodes)
                folder = out/f'images/{prompt_id:05d}/{candidate:02d}'
                save_image(target[0],folder/'teacher.png')
                for method,latent in outputs.items():
                    rgb = decode(latent).float()
                    rows.append(dict(prompt_id=prompt_id,candidate=candidate,seed=seed,method=method,
                        **image_metrics(rgb,target,clamp=False)[0]))
                    save_image(rgb[0],folder/f'{method}.png')
                    manifest.append(dict(prompt_id=prompt_id,prompt=prompt,candidate=candidate,seed=seed,
                        method=method,preview=str((folder/f'{method}.png').relative_to(out)),
                        teacher=str((folder/'teacher.png').relative_to(out))))
                print(f'Prompt {prompt_id+1}/{len(prompts)}, candidate {candidate+1}/{a.candidates}',flush=True)
            save_csv(out/'per_image.csv',rows)
    write_json(out/'summary.json',summarize(rows))
    write_json(out/'manifest.json',dict(records=manifest,candidate_count=a.candidates,
        preview_steps=4,teacher_steps=28,workflow_nfe=a.candidates*4+28,
        full_best_of_k_nfe=a.candidates*28,
        note='Deployment NFE excludes decoding/scoring. Offline evaluation generates every reference image.'))


if __name__ == '__main__':
    main()
