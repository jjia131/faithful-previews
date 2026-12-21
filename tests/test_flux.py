"""Exercise real miniature Diffusers FLUX modules on CPU."""
import unittest
import torch
from diffusers import FluxPipeline, FluxTransformer2DModel, FlowMatchEulerDiscreteScheduler
from trajectory_correction.flux1_dev.backend import Student, pack, unpack, noise, position_ids, teacher_step
from experiments.flux import rollout, checkpoint_state
from experiments.common import restore_parameters

torch.set_num_threads(2)


def tiny():
    return FluxTransformer2DModel(num_layers=1,num_single_layers=1,attention_head_dim=16,
        num_attention_heads=2,joint_attention_dim=32,pooled_projection_dim=16,
        guidance_embeds=True,axes_dims_rope=(4,6,6))


class FluxTests(unittest.TestCase):
    def test_packing_matches_pipeline(self):
        x = torch.randn(2,16,8,8)
        expected = FluxPipeline._pack_latents(x,2,16,8,8)
        self.assertTrue(torch.equal(pack(x),expected))
        self.assertTrue(torch.equal(unpack(expected,64),x))

    def test_native_bf16_teacher_and_adapter_roundtrip(self):
        net = tiny().bfloat16().eval()
        student = Student(net,64,1.,rank=2,steps=4).eval()
        state = {n:v.detach().clone() for n,v in student.named_parameters() if v.requires_grad}
        restore_parameters(student,checkpoint_state(dict(state=state)))
        scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
        scheduler.set_timesteps(4,sigmas=[1.,.75,.5,.25],mu=.7)
        z = noise([5],64).bfloat16()
        condition = (torch.randn(1,8,32).bfloat16(),torch.randn(1,16).bfloat16())
        net.disable_adapters()
        step = teacher_step(net,dict(guidance=3.5,resolution=64))
        x = z.clone()
        img,txt = position_ids(64,8,'cpu',torch.bfloat16)
        with torch.no_grad():
            expected = rollout(step,z,condition,scheduler.sigmas)
            scheduler.set_begin_index(0)
            for t in scheduler.timesteps:
                v = net(hidden_states=x,timestep=t.expand(1).to(x.dtype)/1000,guidance=torch.tensor([3.5]),
                    encoder_hidden_states=condition[0],pooled_projections=condition[1],img_ids=img,txt_ids=txt,return_dict=False)[0]
                x = scheduler.step(v,t,x,return_dict=False)[0]
            self.assertTrue(torch.equal(x,expected))
            net.enable_adapters()
            pred = rollout(student,z,condition,scheduler.sigmas)
            self.assertTrue(torch.isfinite(pred).all())
            self.assertEqual(pred.dtype,torch.float32)

    def test_released_lora_import_and_disable(self):
        from peft import get_peft_model_state_dict
        net = tiny()
        student = Student(net,64,1.,rank=2,steps=4)
        state = get_peft_model_state_dict(net,adapter_name='step_0')
        state = {'transformer.'+k:v for k,v in state.items()}
        FluxPipeline.load_lora_into_transformer(state,network_alphas=None,transformer=net,adapter_name='distilled')
        net.set_adapter('distilled')
        net.disable_adapters()
        net.enable_adapters()
        self.assertIn('distilled',net.peft_config)

    def test_resume_checkpoint_is_not_silently_ema(self):
        with self.assertRaises(ValueError):
            checkpoint_state(dict(state={},optimizer={}))


if __name__ == '__main__':
    unittest.main()
