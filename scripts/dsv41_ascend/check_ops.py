# SPDX-License-Identifier: Apache-2.0
"""Run from the RL-Kernel root: bash scripts/dsv41_ascend/run.sh ops [cpu|npu]."""

import sys

import torch

from rl_engine.models.deepseek_v41 import ascend as ops


def check(device):
    torch.manual_seed(1)
    torch.set_num_threads(1)
    x = torch.randn(4, 128).bfloat16()
    x[0].zero_()
    blocks = x.float().reshape(-1, 32)
    scale = (blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448).log2().ceil().exp2()
    rounded = ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).reshape_as(x)
    torch.testing.assert_close(
        ops.round_mxfp8(x.to(device)).cpu(), rounded.bfloat16(), atol=0, rtol=0
    )
    q = torch.randn(19, 4, 16, requires_grad=True)
    kv = torch.randn(7, 16, requires_grad=True)
    idx = torch.tensor([[2, 0, 2, -1]] * 19)
    lengths = torch.arange(19) % 4
    sink = torch.randn(4)
    # Independent reference excludes padded positions and adds one zero-valued sink.
    expected = []
    for row, n in enumerate(lengths.tolist()):
        vals = kv[idx[row, :n]]
        logits = torch.cat((q[row] @ vals.T / 4, sink[:, None]), -1)
        expected.append(logits.softmax(-1)[:, :-1] @ vals)
    expected = torch.stack(expected)
    grad = torch.randn_like(expected)
    expected.backward(grad)
    inputs = [x.detach().to(device) for x in (q, kv, idx[:, None], lengths, sink)]
    out, lse = ops.sparse_attention(*inputs, 0.25)
    dq, dk = ops.sparse_attention_backward(*inputs, 0.25, out, lse, grad.to(device))
    for got, ref in ((out, expected), (dq, q.grad), (dk, kv.grad)):
        torch.testing.assert_close(got.cpu(), ref, atol=2e-4, rtol=2e-4)

    h = torch.randn(9, 16, requires_grad=True)
    w = torch.randn(4100, 16)
    labels = torch.arange(4091, 4100)
    z = h @ w.T / 0.8
    ref = z.log_softmax(-1)[torch.arange(9), labels]
    ref.sum().backward()
    x = h.detach().to(device).requires_grad_()
    lp, norm = ops.selected_logprob(x, w.to(device), labels.to(device), 0.8, 4)
    lp.sum().backward()
    for got, want in ((lp, ref), (norm, z.logsumexp(-1)), (x.grad, h.grad)):
        torch.testing.assert_close(got.cpu(), want, atol=2e-4, rtol=2e-4)

    streams = torch.randn(3, 4, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.ones(4, 32, device=device)
    mask = torch.tensor([True, False, True], device=device)
    y = ops.engram_gate(streams, torch.randn(3, 160, device=device), weights, weights, mask)
    torch.testing.assert_close(y[1], streams[1])
    v, post, comb, pre = ops.mhc_pre_delayed(
        y,
        torch.randn(24, 128, device=device) / 16,
        torch.ones(3, device=device),
        torch.zeros(24, device=device),
    )
    mixed = ops.mhc_post(v, y, post, comb)
    ops.hc_collapse(mixed, pre, weights[0]).float().sum().backward()
    assert torch.isfinite(streams.grad).all() and streams.grad.abs().sum() > 0
    print(f"{device}: MXFP8, sparse attention, selected logprob, Engram and mHC checks passed")


def lora_step(device):
    """Test a shared LoRA projection, sparse attention and a frozen LM head."""
    import os
    import torch.distributed as dist

    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group("hccl" if device == "npu" else "gloo")
    try:
        torch.manual_seed(7)
        a = torch.nn.Parameter(torch.randn(32, 4, device=device) / 8)
        b = torch.nn.Parameter(torch.zeros(4, 32, device=device))
        optimizer = torch.optim.SGD([a, b], lr=0.01)
        torch.manual_seed(8 + (dist.get_rank() if distributed else 0))
        h = torch.randn(8, 32, device=device)
        w = torch.randn(128, 32, device=device)
        kv = torch.randn(8, 8, device=device)
        targets = torch.arange(8, device=device)
        indices = targets.expand(8, -1)
        sink = h.new_zeros(4)
        for _ in range(2):
            optimizer.zero_grad()
            q = (h + h @ a @ b).reshape(8, 4, 8)
            out, _ = ops.sparse_attention(q, kv, indices, targets + 1, sink, 8**-0.5)
            logp, _ = ops.selected_logprob(out.flatten(1), w, targets)
            loss = -logp.mean()
            loss.backward()
            for p in (a, b):
                if distributed:
                    dist.all_reduce(p.grad)
                    p.grad.div_(dist.get_world_size())
                assert torch.isfinite(p.grad).all()
            optimizer.step()
        assert a.grad.abs().sum() > 0 and b.abs().sum() > 0
        if distributed:
            other = b.detach().clone()
            dist.broadcast(other, 0)
            torch.testing.assert_close(other, b)
        print(f"{device}: two synthetic LoRA updates passed")
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    import os

    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if device == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    check(device)
    lora_step(device)
