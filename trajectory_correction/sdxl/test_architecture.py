"""Architecture and rollout unit tests for SDXLStepCFGLora."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

SHARED = Path(__file__).resolve().parent
if str(SHARED) not in sys.path:
    sys.path.append(str(SHARED))
from loss import endpoint_loss

from model import SDXLStepCFGLora
from trajectory import rollout


class TinyAttention(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.to_q = nn.Linear(width, width, bias=False)
        self.to_k = nn.Linear(width, width, bias=False)
        self.to_v = nn.Linear(width, width, bias=False)
        self.to_out = nn.Sequential(nn.Linear(width, width, bias=False))

    def forward(self, value):
        return self.to_out(self.to_q(value) + self.to_k(value) + self.to_v(value))


class TinyUNet(nn.Module):
    """Minimal SDXL-shaped UNet stub accepting added_cond_kwargs."""

    def __init__(self):
        super().__init__()
        self.attn = TinyAttention()
        self.dtype = torch.float32

    def disable_gradient_checkpointing(self):
        pass

    def forward(self, sample, timestep, encoder_hidden_states,
                added_cond_kwargs=None, return_dict=False):
        del timestep, added_cond_kwargs
        output = self.attn(sample + encoder_hidden_states)
        return (output,) if not return_dict else SimpleNamespace(sample=output)


def _make_added(batch, device=None):
    kw = dict(device=device) if device else {}
    return {
        "text_embeds": torch.zeros(batch, 4, **kw),
        "time_ids": torch.zeros(batch, 6, **kw),
    }


class ArchitectureChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.student = SDXLStepCFGLora(TinyUNet(), rank=2, alpha=2)

    def test_three_adapters_exist_and_backbone_is_frozen(self):
        for step in range(3):
            self.assertTrue(self.student.adapter_parameter_names(step))
        self.assertTrue(all(not p.requires_grad for n, p in self.student.named_parameters()
                            if ".base." in n))
        self.assertEqual(len(self.student.replaced_modules), 4)

    def test_adapters_are_fp32(self):
        for name, parameter in self.student.named_parameters():
            if parameter.requires_grad:
                self.assertEqual(parameter.dtype, torch.float32, msg=name)

    def test_each_transition_receives_gradient(self):
        loss = 0
        for step in range(3):
            x = torch.randn(2, 3, 8)
            text = torch.randn(2, 3, 8)
            cfg = torch.tensor([1., 7.])
            added = _make_added(2)
            loss = loss + self.student.denoise(
                x, 10 - step, text, added, cfg, step, False
            ).square().mean()
        loss.backward()
        for step in range(3):
            grads = [p.grad for n, p in self.student.named_parameters()
                     if f".adapters.{step}.up.weight" in n]
            self.assertTrue(grads and all(g is not None and g.abs().sum() > 0 for g in grads))

    def test_full_rollout_backpropagates_through_every_adapter(self):
        noise = torch.randn(2, 3, 8)
        positive, negative = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
        pooled, negative_pooled = torch.zeros(2, 4), torch.zeros(2, 4)
        time_ids, negative_time_ids = torch.zeros(2, 6), torch.zeros(2, 6)
        alphas = torch.linspace(0.999, 0.001, 1000)
        states = rollout(
            self.student, noise, positive, negative, pooled, negative_pooled,
            time_ids, negative_time_ids, torch.tensor([3., 7.]), alphas,
            checkpoint_calls=False,
        )
        self.assertEqual(states.shape, (2, 3, 3, 8))
        terminal = states[:, -1]
        loss, _, _ = endpoint_loss(terminal, torch.zeros_like(terminal), lambda x: 2 * x)
        loss.backward()
        for step in range(3):
            grads = [p.grad for n, p in self.student.named_parameters()
                     if f".adapters.{step}.up.weight" in n]
            self.assertTrue(grads and all(g is not None and torch.isfinite(g).all()
                                          and g.abs().sum() > 0 for g in grads))

    def test_rejects_incompatible_adapter_count(self):
        with self.assertRaises(ValueError):
            SDXLStepCFGLora(TinyUNet(), rank=2, alpha=2, steps=2)

    def test_cfg1_recipe_loss_reduction_order(self):
        terminal = torch.tensor([1., 3.]).reshape(2, 1, 1, 1).requires_grad_()
        target = torch.zeros_like(terminal).detach()
        decoder = nn.Conv2d(1, 1, 1, bias=False).requires_grad_(False)
        decoder.weight.data.fill_(2.)
        loss, pixel, latent = endpoint_loss(terminal, target, decoder)
        expected = 0.1 * torch.log(pixel + 1e-6).mean() + 0.05 * latent.mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(torch.isfinite(terminal.grad).all())
        self.assertIsNone(decoder.weight.grad)


if __name__ == "__main__":
    unittest.main()
