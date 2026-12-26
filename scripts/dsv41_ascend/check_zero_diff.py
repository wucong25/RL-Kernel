# SPDX-License-Identifier: Apache-2.0
"""Run with the patched RL-Kernel root in PYTHONPATH."""

import unittest
from unittest.mock import patch

import torch
from verl_zero_diff import compare
from reference import ExpertActivation, compressed_rope, compressed_rows
from weights import WindowWeights
from rl_engine.kernels.ops.pytorch.activation.silu_and_mul_clamp import (
    silu_and_mul_clamp,
    silu_and_mul_clamp_backward,
)


class ZeroDiffChecks(unittest.TestCase):
    def test_compressed_rope(self):
        from rl_engine.models.deepseek_v4.rope import rope_cos_sin
        from rl_engine.models.deepseek_v41.config import Dsv41Config, release_config

        cfg = Dsv41Config.from_dict(release_config())
        expected = rope_cos_sin(cfg, 2, 128, device="cpu")
        actual = torch.cat(compressed_rope(cfg, torch.arange(128)), dim=1)
        self.assertTrue(torch.equal(actual, expected))

    def test_compressed_rows(self):
        x = torch.tensor([[2, 0], [0, 4], [3, 0], [0, 2]], dtype=torch.bfloat16)
        eye = torch.eye(2, dtype=x.dtype)
        norm = torch.ones(2)
        pair = compressed_rows(x, (eye, eye * 0, norm), 2, 1e-20)
        expected = torch.tensor([[1.0, 2.0], [1.5, 1.0]])
        torch.testing.assert_close(pair, expected / expected.square().mean(1, keepdim=True).sqrt())
        single = compressed_rows(x, (eye, None, norm), 1, 1e-20)
        torch.testing.assert_close(single, torch.eye(2).repeat(2, 1) * 2**0.5)

    def test_packed_int4(self):
        loader = WindowWeights.__new__(WindowWeights)
        loader.device = "cpu"
        # Low nibble is output row 0, high nibble row 1.
        tensors = {
            "p.weight": torch.tensor([[120, -113, 1]], dtype=torch.int8),
            "p.weight_scale": torch.tensor([[0.5], [0.25]]),
            "p.weight_offset": torch.zeros(2, 1),
            "p.scale_bias": torch.tensor([[-32.0], [-2.0]]),
        }
        with patch.object(loader, "tensor", side_effect=tensors.__getitem__):
            expected = torch.tensor([[-4.0, -0.5, 0.5], [1.75, -2.0, 0.0]], dtype=torch.bfloat16)
            self.assertTrue(torch.equal(loader.linear("p"), expected))
            tensors["p.scale_bias"][0] += 1
            with self.assertRaises(ValueError):
                loader.linear("p")

    def test_exact_score(self):
        ref = torch.tensor([[-2.0, -3.0]])
        mask = torch.tensor([[True, False]])
        test = ref.clone()
        test[0, 1] = 9
        self.assertEqual(compare(ref, test, mask, "padding"), 0)
        test[0, 0] = torch.nextafter(ref[0, 0], torch.tensor(0.0))
        with self.assertRaises(RuntimeError):
            compare(ref, test, mask, "one ULP")
        for value in (float("inf"), float("nan")):
            test[0, 0] = value
            with self.assertRaises(ValueError):
                compare(ref, test, mask, "nonfinite")
        with self.assertRaises(ValueError):
            compare(ref, ref, torch.zeros_like(mask), "empty")

    def test_expert_activation(self):
        torch.manual_seed(42)
        z = (torch.randn(128, 256) * 10).bfloat16()
        for start in (0, 128):
            z[0, start : start + 4] = torch.tensor([float("nan"), 10, -10, 0])
        z.requires_grad_()
        y = ExpertActivation.apply(z, 10.0)
        dh = torch.randn_like(y)
        y.backward(dh)
        self.assertTrue(torch.equal(y, silu_and_mul_clamp(z, 10.0)))
        self.assertTrue(torch.equal(z.grad, silu_and_mul_clamp_backward(dh, z, 10.0)))
        self.assertGreater(z.grad.count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
