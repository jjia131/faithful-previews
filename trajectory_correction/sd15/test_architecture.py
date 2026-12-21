import unittest
import torch
from torch import nn
from model import SD15StepCFGLora

class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__(); self.to_q=nn.Linear(4,4); self.to_k=nn.Linear(4,4); self.to_v=nn.Linear(4,4); self.to_out=nn.Sequential(nn.Linear(4,4))
    def forward(self,sample,timestep,encoder_hidden_states,return_dict=False):
        del timestep; y=self.to_out[0](self.to_q(sample)+self.to_k(sample)+self.to_v(sample)+encoder_hidden_states); return (y,)

class Contract(unittest.TestCase):
    def test_injection_and_frozen_backbone(self):
        m=SD15StepCFGLora(TinyUNet(),rank=2,alpha=2,steps=3)
        self.assertEqual(len(m.replaced_modules),4); self.assertTrue(all(not p.requires_grad for n,p in m.named_parameters() if '.base.' in n))
    def test_zero_initialized_lora_is_backbone(self):
        m=SD15StepCFGLora(TinyUNet(),rank=2,alpha=2,steps=3); x=torch.randn(2,4); text=torch.randn(2,4); cfg=torch.tensor([1.,9.])
        torch.testing.assert_close(m.denoise(x,333,text,cfg,0,False),m.denoise(x,333,text,cfg,2,False))
    def test_cfg_gate_can_change_output(self):
        m=SD15StepCFGLora(TinyUNet(),rank=2,alpha=2,steps=3); branch=m.unet.to_q.adapters[0]; nn.init.normal_(branch.up.weight); nn.init.normal_(branch.cfg_gate.weight)
        x=torch.randn(2,4); text=torch.randn(2,4); a=m.denoise(x,333,text,torch.ones(2),0,False); b=m.denoise(x,333,text,torch.full((2,),9.),0,False); self.assertFalse(torch.allclose(a,b))
if __name__=='__main__': unittest.main()
