"""SD1.5 frozen UNet with one CFG-gated LoRA per trajectory transition."""
from __future__ import annotations
import math
from contextlib import contextmanager
from dataclasses import dataclass
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

DEFAULT_TIMESTEPS = (666, 333, 0)
LORA_TARGETS = ("to_q", "to_k", "to_v", "to_out.0")

class CFGFourierFeatures(nn.Module):
    def __init__(self, frequencies=16, cfg_max=9.0):
        super().__init__(); self.cfg_max=float(cfg_max)
        omega = 2.0 ** torch.linspace(0., 4., frequencies) * math.pi/(cfg_max-1.)
        self.register_buffer("omega", omega); self.output_dim=2*frequencies+1
    def forward(self, cfg):
        x=cfg.float().reshape(-1,1)-1.; a=x*self.omega.reshape(1,-1)
        return torch.cat((x/(self.cfg_max-1.), a.sin(), a.cos()), 1)

@dataclass
class _Context:
    step: int|None=None; features: torch.Tensor|None=None; scale: float=1.

class _Branch(nn.Module):
    def __init__(self, inp, out, rank, alpha, cfg_dim):
        super().__init__(); self.down=nn.Linear(inp,rank,bias=False); self.up=nn.Linear(rank,out,bias=False)
        self.cfg_gate=nn.Linear(cfg_dim,rank,bias=True); self.scale=float(alpha)/rank
        nn.init.kaiming_uniform_(self.down.weight,a=math.sqrt(5)); nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.cfg_gate.weight); nn.init.zeros_(self.cfg_gate.bias)
    def forward(self,x,f):
        g=self.cfg_gate(f)
        while g.ndim<x.ndim: g=g.unsqueeze(1)
        return self.up(self.down(x)*(1.+torch.tanh(g)))*self.scale

class _Linear(nn.Module):
    def __init__(self, base, context, steps, rank, alpha, cfg_dim):
        super().__init__(); self.base=base; self.base.requires_grad_(False); self._context=context
        self.adapters=nn.ModuleList([_Branch(base.in_features,base.out_features,rank,alpha,cfg_dim) for _ in range(steps)])
    def forward(self,x):
        y=self.base(x); c=self._context
        if c.step is not None:
            if c.features is None: raise RuntimeError("missing CFG features")
            y=y+c.scale*self.adapters[c.step](x,c.features)
        return y

class SD15StepCFGLora(nn.Module):
    def __init__(self,unet,rank=64,alpha=64.,steps=len(DEFAULT_TIMESTEPS),cfg_max=9.,targets=LORA_TARGETS):
        super().__init__(); self.unet=unet; self.rank=int(rank); self.steps=int(steps); self.targets=tuple(targets)
        self.unet.requires_grad_(False)
        if hasattr(self.unet,"disable_gradient_checkpointing"): self.unet.disable_gradient_checkpointing()
        self.cfg_encoder=CFGFourierFeatures(cfg_max=cfg_max); self._active=_Context(); found=[]
        def inject(mod,prefix=""):
            for name,child in list(mod.named_children()):
                path=f"{prefix}.{name}" if prefix else name
                if isinstance(child,nn.Linear) and any(path==t or path.endswith("."+t) for t in self.targets):
                    setattr(mod,name,_Linear(child,self._active,self.steps,self.rank,alpha,self.cfg_encoder.output_dim)); found.append(path)
                else: inject(child,path)
        inject(self.unet); self.replaced_modules=tuple(found)
        if not found: raise ValueError(f"No SD1.5 attention projections matched {self.targets}")
    @contextmanager
    def _activate(self,step,cfg,scale):
        old=self._active.step,self._active.features,self._active.scale
        self._active.step=None if step is None else int(step); self._active.features=None if step is None else self.cfg_encoder(cfg); self._active.scale=float(scale)
        try: yield
        finally: self._active.step,self._active.features,self._active.scale=old
    def denoise(self,sample,timestep,encoder_hidden_states,cfg,step_index,checkpoint_call=True,lora_scale=1.):
        if not isinstance(timestep,torch.Tensor): timestep=torch.full((sample.shape[0],),int(timestep),device=sample.device,dtype=torch.long)
        elif timestep.ndim==0: timestep=timestep.expand(sample.shape[0])
        def call(x,t,text,s):
            with self._activate(step_index,s,lora_scale): return self.unet(x,t,encoder_hidden_states=text,return_dict=False)[0]
        return checkpoint(call,sample,timestep,encoder_hidden_states,cfg,use_reentrant=False) if checkpoint_call and torch.is_grad_enabled() else call(sample,timestep,encoder_hidden_states,cfg)
    def trainable_state(self): return {n:p.detach().cpu().clone() for n,p in self.named_parameters() if p.requires_grad}
    def restore(self,state):
        params={n:p for n,p in self.named_parameters() if p.requires_grad}
        if set(params)!=set(state): raise ValueError("Checkpoint trainable parameter set does not match this architecture")
        with torch.no_grad():
            for n,v in state.items(): params[n].copy_(v)
