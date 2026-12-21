"""CPU checks for the new evaluation paths; no model downloads."""
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from experiments.common import image_metrics, restore_parameters, prepare_output
from experiments.ranking import pool_statistics, evaluate_records, aggregate_pools
from noise_correction.core import alphas, timesteps, ddim, correct, optimize_noise

torch.set_num_threads(2)


class NoiseTests(unittest.TestCase):
    def test_ddim_explicit_clip_and_input_gradient(self):
        from diffusers import DDIMScheduler
        class Denoiser(nn.Module):
            def forward(self,x,t):
                return SimpleNamespace(sample=.13*x + float(t)*1e-5)
        model = Denoiser()
        z = torch.randn(2,3,8,8,requires_grad=True)
        a = alphas()
        actual = ddim(model,z,a,(666,333,0),gradients=True)
        scheduler = DDIMScheduler(num_train_timesteps=1000,clip_sample=True,set_alpha_to_one=True)
        scheduler.alphas_cumprod = a
        scheduler.set_timesteps(3)
        expected = z.detach().clone()
        for t in scheduler.timesteps:
            expected = scheduler.step(model(expected,t).sample,t,expected,use_clipped_model_output=True).prev_sample
        torch.testing.assert_close(actual,expected)
        actual.square().sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(z.grad.abs().sum()),0)

    def test_norm_projection_and_grid(self):
        z,d = torch.randn(2,3,8,8),torch.randn(2,3,8,8)
        torch.testing.assert_close(correct(z,d).flatten(1).norm(dim=1),z.flatten(1).norm(dim=1))
        torch.testing.assert_close(correct(z,d,0),z)
        self.assertEqual(timesteps(3),(666,333,0))
        self.assertEqual(timesteps(4,1),(751,501,251,1))
        with self.assertRaises(ValueError):
            timesteps(1000,1)

    def test_oracle_keeps_best_and_backbone_frozen(self):
        class Denoiser(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(.8),requires_grad=False)
            def forward(self,x,t):
                return SimpleNamespace(sample=x*self.weight)
        m = Denoiser()
        z = torch.randn(1,3,4,4)*.2
        a = alphas()
        target = ddim(m,z+.2,a,(666,333,0)).detach()
        before = (ddim(m,z,a,(666,333,0))-target).square().mean()
        best = optimize_noise(m,z,target,a,(666,333,0),8,.03)
        after = (ddim(m,best,a,(666,333,0))-target).square().mean()
        self.assertLess(float(after),float(before))
        self.assertIsNone(m.weight.grad)

    def test_rgb_metric_and_per_image_psnr(self):
        x = torch.tensor([0.,1.]).reshape(2,1,1,1)
        y = torch.ones_like(x)
        metrics = image_metrics(x,y)
        self.assertAlmostEqual(metrics[0]['mse'],.25)
        self.assertAlmostEqual(metrics[0]['psnr'],6.0206,places=4)
        self.assertEqual(metrics[1]['psnr'],120.)
        self.assertNotEqual(image_metrics(x*4,y,clamp=False),image_metrics(x*4,y))

    def test_checkpoint_restore_is_strict(self):
        m = nn.Linear(2,2)
        state = {n:v.detach().clone() for n,v in m.named_parameters()}
        restore_parameters(m,state)
        with self.assertRaises(ValueError):
            restore_parameters(m,{})
        state['weight'] = torch.zeros(1,2)
        with self.assertRaises(ValueError):
            restore_parameters(m,state)

    def test_output_does_not_mix_runs(self):
        with tempfile.TemporaryDirectory() as d:
            prepare_output(d,{'seed':1})
            with self.assertRaises(ValueError):
                prepare_output(d,{'seed':2})


class RankingTests(unittest.TestCase):
    def test_selected_score_uses_teacher_not_preview(self):
        row = pool_statistics([.1,.9,.2],[5.,2.,4.])
        self.assertEqual(row['selected_candidate'],1)
        self.assertEqual(row['selected_score'],2.)
        self.assertEqual(row['regret'],3.)
        self.assertEqual(row['oracle_score'],5.)
        self.assertAlmostEqual(row['random_score'],11/3)

    def test_ties_are_explicit_and_finite(self):
        row = pool_statistics([1.,1.],[2.,3.])
        self.assertEqual(row['selected_candidate'],0)
        self.assertIsNone(row['spearman'])
        result = aggregate_pools([dict(method='ours',metric='test',**row)])
        self.assertEqual(result['ours']['test']['spearman_defined_prompts'],0)
        with self.assertRaises(ValueError):
            pool_statistics([float('nan'),1.],[1.,2.])

    def test_pool_identity_and_seed_selection(self):
        records = [dict(method=method,prompt_id=0,prompt='test',candidate=i,seed=10+i,
            teacher=f't{i}',preview=f'{method}{i}') for method in ('a','b') for i in range(2)]
        score = lambda path,prompt: float(path[-1])
        rows,_ = evaluate_records(records,score)
        self.assertEqual(rows[0]['selected_seed'],11)
        records[-1]['seed'] = 100
        with self.assertRaises(ValueError):
            evaluate_records(records,score)


if __name__ == '__main__':
    unittest.main()
