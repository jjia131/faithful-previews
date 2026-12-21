"""Generate SD1.5 Teacher60 endpoint cache from newline-delimited prompts."""
import argparse, json, sys
from pathlib import Path
import torch
from diffusers import StableDiffusionPipeline

HERE = Path(__file__).resolve().parent
EVAL = HERE.parents[0] / "evaluation"
sys.path.insert(0, str(EVAL))
from cond_cfg_common import CFG_VALUES, GROUP_SPLITS, encode_prompt_pair, sample_latent, cfg_label

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prompts', type=Path, required=True, help='At least 25,100 prompt lines; empty lines are preserved.')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', default='stable-diffusion-v1-5/stable-diffusion-v1-5')
    p.add_argument('--split', choices=GROUP_SPLITS, nargs='+', default=['train','val','test'])
    p.add_argument('--steps', type=int, default=60)
    p.add_argument('--cfg-values', type=float, nargs='+', default=list(CFG_VALUES))
    p.add_argument('--negative-prompt', default='')
    p.add_argument('--seed', type=int, default=12345)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--limit', type=int, help='Optional smoke limit per split.')
    a=p.parse_args()
    prompts=[x.rstrip('\r\n') for x in a.prompts.expanduser().open(encoding='utf-8')]
    if len(prompts)<25100: raise ValueError(f'Expected >=25,100 prompt lines; found {len(prompts)}')
    device=torch.device(f'cuda:{a.gpu}' if torch.cuda.is_available() else 'cpu')
    pipe=StableDiffusionPipeline.from_pretrained(a.model, torch_dtype=torch.float32, safety_checker=None, requires_safety_checker=False).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.unet.eval().requires_grad_(False); pipe.vae=None
    local_model = Path(a.model).expanduser().exists()
    model_identity = Path(a.model).name if local_model else a.model
    meta={'format_version':1,'complete':False,'model_family':'sd15','pretrained_model':model_identity,'local_model':local_model,'teacher_steps':a.steps,'cfg_values':list(a.cfg_values),'seed':a.seed,'splits':a.split}
    a.output.mkdir(parents=True,exist_ok=True); (a.output/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    for split in a.split:
      start,end=GROUP_SPLITS[split]; ids=list(range(start,end))
      if a.limit is not None: ids=ids[:a.limit]
      for index in ids:
        group=a.output/split/'groups'/f'group_{index:06d}'; (group/'targets').mkdir(parents=True,exist_ok=True)
        if (group/'base.pt').exists() and all((group/'targets'/f'cfg_{cfg_label(c)}.pt').exists() for c in a.cfg_values): continue
        prompt=prompts[index]; pos,neg=encode_prompt_pair(pipe,[prompt],a.negative_prompt,device)
        sample_seed=a.seed+index
        gen=torch.Generator(device=device).manual_seed(sample_seed)
        noise=torch.randn((1,4,64,64),generator=gen,device=device,dtype=torch.float32)
        base={'group_id':index,'prompt_index':index,'candidate_index':0,'seed':sample_seed,'prompt':prompt,'noise':noise[0].cpu(),'prompt_embeds':pos[0].cpu(),'negative_prompt_embeds':neg[0].cpu()}
        torch.save(base,group/'base.pt')
        all_cfg=torch.tensor(a.cfg_values,device=device,dtype=torch.float32)
        teacher=sample_latent(pipe.unet,noise.expand(len(a.cfg_values),-1,-1,-1),pos.expand(len(a.cfg_values),-1,-1),neg.expand(len(a.cfg_values),-1,-1),all_cfg,a.steps,device)
        for cfg,latent in zip(a.cfg_values,teacher):
          torch.save({'cfg':float(cfg),'teacher_latent':latent.cpu()},group/'targets'/f'cfg_{cfg_label(cfg)}.pt')
      print(f'{split}: {len(ids)} groups completed',flush=True)
    meta['complete']=True; (a.output/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__': main()
