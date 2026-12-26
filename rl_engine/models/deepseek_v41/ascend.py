# SPDX-License-Identifier: Apache-2.0
"""DSv4.1 eager training ops for torch_npu. FP32 reductions, no CUDA imports."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def head_logits(hidden, weight):
    # Tile the vocabulary so the full frozen head is never expanded to FP32.
    return torch.cat([F.linear(hidden.float(), w.float()) for w in weight.split(4096)], dim=-1)


def _logprob(hidden, weight, targets, temperature):
    logits = head_logits(hidden, weight) / temperature
    lse = logits.logsumexp(-1)
    return logits.gather(1, targets.long()[:, None]).squeeze(1) - lse, lse


def selected_logprob(hidden, weight, targets, temperature=1.0, chunk_rows=64):
    if temperature <= 0 or chunk_rows <= 0 or targets.shape != hidden.shape[:1]:
        raise ValueError("expected positive temperature/chunk_rows and one target per token")
    chunks = []
    for start in range(0, len(hidden), chunk_rows):
        h = hidden[start : start + chunk_rows]
        t = targets[start : start + chunk_rows]
        # Recompute logits during backward instead of retaining a [tokens, vocab] tape.
        if torch.is_grad_enabled() and h.requires_grad:
            pair = checkpoint(
                _logprob, h, weight, t, temperature, use_reentrant=False, preserve_rng_state=False
            )
        else:
            pair = _logprob(h, weight, t, temperature)
        chunks.append(pair)
    return torch.cat([x[0] for x in chunks]), torch.cat([x[1] for x in chunks])


def _norm(y, weight, eps):
    y = y.bfloat16()
    if weight is None:
        return y
    x = y.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.float()).bfloat16()


def hc_collapse(streams, pre, norm_weight=None, eps=1e-20):
    y = (streams.float() * pre.float().unsqueeze(-1)).sum(1)
    return _norm(y, norm_weight, eps)


def mhc_pre_delayed(streams, fn, scale, base, pre_in=None, norm_weight=None, eps=1e-20):
    from rl_engine.kernels.ops.pytorch.mhc.dsv4_mhc import controller

    x = streams.flatten(1).float()
    raw = F.linear(x, fn.float())[:, :24]
    ss = x.square().sum(-1)
    ctl = controller(raw, ss, scale, base, x.shape[-1], rms_eps=eps)
    if pre_in is None:
        y = _norm(streams[:, 0], norm_weight, eps)
    else:
        y = hc_collapse(streams, pre_in, norm_weight, eps)
    return y, ctl["post"], ctl["comb"], ctl["pre"]


def mhc_post(x, streams, post, comb):
    mixed = torch.bmm(comb.float().transpose(1, 2), streams.float())
    return (post.float().unsqueeze(-1) * x.float().unsqueeze(1) + mixed).bfloat16()


def engram_gate(x, kv, q_weight, k_weight, mask=None, eps=1e-20):
    h = x.shape[-1]
    key = kv[:, :-h].reshape_as(x).float()
    value = kv[:, -h:].float()
    xf = x.float()
    dot = (xf * q_weight.float() * k_weight.float() * key).sum(-1)
    dot = dot * torch.rsqrt(xf.square().mean(-1) + eps)
    dot = dot * torch.rsqrt(key.square().mean(-1) + eps) * (h**-0.5)
    root = dot.abs().clamp_min(1e-6).sqrt()
    gate = torch.sigmoid(torch.where(dot < 0, -root, root))
    if mask is not None:
        gate = gate.masked_fill(~mask[:, None], 0)
    return (xf + gate.unsqueeze(-1) * value[:, None]).bfloat16()


def _attention_tiles(q, workspace, indices, lens, sink, scale):
    # Shared KV across heads. Bound gather storage even on long packed sequences.
    t, heads, dim = q.shape
    width = indices.shape[-1]
    idx = indices.reshape(t, width)
    slots = torch.arange(width, device=q.device)
    kv = workspace.reshape(-1, dim)
    for start in range(0, t, 16):
        rows = slice(start, start + 16)
        ids = idx[rows].long()
        valid = (slots < lens.reshape(-1)[rows, None]) & (ids >= 0)
        ids = ids.masked_fill(~valid, 0)
        values = kv[ids].float().masked_fill(~valid[..., None], 0)
        scores = torch.bmm(q[rows].float(), values.transpose(1, 2)) * scale
        scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
        null = sink.float().reshape(1, heads, 1).expand(len(ids), -1, -1)
        logits = torch.cat((scores, null), -1)
        yield rows, ids, values, logits.softmax(-1)[..., :-1], logits.logsumexp(-1)


def sparse_attention(q, workspace, indices, lens, sink, scale):
    out = torch.empty_like(q)
    lse = q.new_empty(q.shape[:2], dtype=torch.float32)
    for rows, _, values, prob, norm in _attention_tiles(q, workspace, indices, lens, sink, scale):
        out[rows] = torch.bmm(prob, values).to(q.dtype)
        lse[rows] = norm
    return out, lse


def sparse_attention_backward(q, workspace, indices, lens, sink, scale, out, lse, dout):
    # Recompute probabilities in FP32. Every shared KV row contributes as key and value.
    dq = torch.empty_like(q)
    dim = q.shape[-1]
    dw = workspace.new_zeros((workspace.numel() // dim, dim), dtype=torch.float32)
    for rows, ids, values, prob, _ in _attention_tiles(q, workspace, indices, lens, sink, scale):
        grad = dout[rows].float()
        dp = torch.bmm(grad, values.transpose(1, 2))
        ds = prob * (dp - (dp * prob).sum(-1, keepdim=True)) * scale
        dq[rows] = torch.bmm(ds, values).to(q.dtype)
        dv = torch.bmm(prob.transpose(1, 2), grad)
        dk = torch.bmm(ds.transpose(1, 2), q[rows].float())
        dw.index_add_(0, ids.flatten(), (dv + dk).reshape(-1, dim))
    return dq, dw.to(workspace.dtype)


def round_mxfp8(x, block=32):
    """E4M3 round-to-nearest-even via FP32 steps (A3 has no native E4M3 cast)."""
    blocks = x.float().unflatten(-1, (-1, block))
    peak = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(peak / 448.0)))
    z = (blocks / scale).clamp(-448.0, 448.0)
    exponent = torch.floor(torch.log2(z.abs().clamp_min(2**-6)))
    step = torch.exp2(exponent - 3)
    return ((z / step).round() * step * scale).reshape_as(x).bfloat16()
