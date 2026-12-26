# SPDX-License-Identifier: Apache-2.0
"""Single-node DSv4.1 short-context checks with optional checkpoint and verl rollout."""

import math
import os
import sys
from dataclasses import replace
from datetime import timedelta

import torch
import torch.distributed as dist
from rl_engine.kernels.ops.pytorch.router.dsv4_router import route_topk
from rl_engine.models.deepseek_v41 import ascend as ops
from rl_engine.models.deepseek_v41.config import Dsv41Config, release_config
from torch.distributed.nn.functional import all_reduce


class ExpertActivation(torch.autograd.Function):
    """Keep the RL-Kernel BF16 rounding and propagate gradients through frozen experts."""

    @staticmethod
    def forward(ctx, z, limit):
        ctx.save_for_backward(z)
        ctx.limit = limit
        gate, up = z.float().chunk(2, dim=-1)
        g = torch.where(gate < limit, gate, limit)
        u = torch.where(up < limit, up, limit).clamp_min(-limit)
        act = (g / (torch.exp(-g) + 1.0)).bfloat16()
        return (act.float() * (u + 0.0)).bfloat16()

    @staticmethod
    def backward(ctx, dh):
        (z,) = ctx.saved_tensors
        gate, up = z.float().chunk(2, dim=-1)
        limit = ctx.limit
        g = torch.where(gate < limit, gate, limit)
        u = torch.where(up < limit, up, limit).clamp_min(-limit)
        denominator = torch.exp(-g) + 1.0
        sig = torch.ones_like(g) / denominator
        dsilu = sig * ((g * (1.0 - sig)) + 1.0)
        act = (g / denominator).bfloat16().float()
        dg = torch.where(gate < limit, (dh.float() * u) * dsilu, 0.0)
        du = torch.where((up > -limit) & (up < limit), dh.float() * act, 0.0)
        return torch.cat([dg, du], dim=1).bfloat16(), None


def compressed_rope(cfg, positions):
    """RL-Kernel YaRN without importing the CUDA-only DSv4 config."""
    spec = cfg.rope_scaling
    dim, base = cfg.qk_rope_head_dim, cfg.compress_rope_theta
    original = spec["original_max_position_embeddings"]

    def boundary(rotations):
        return dim * math.log(original / (2 * math.pi * rotations)) / (2 * math.log(base))

    low = max(0, math.floor(boundary(spec.get("beta_fast", 32))))
    high = min(dim - 1, math.ceil(boundary(spec.get("beta_slow", 1))))
    channel = torch.arange(dim // 2, dtype=torch.float32, device=positions.device)
    mix = 1 - ((channel - low) / (high - low or 0.001)).clamp(0, 1)
    freq = base ** (2 * channel / dim)
    inv = (1 / (spec["factor"] * freq)) * (1 - mix) + (1 / freq) * mix
    angle = positions.float()[:, None] * inv
    return angle.cos(), angle.sin()


def compressed_rows(hidden, weights, ratio, eps):
    """Pool completed pairs with per-channel gates, or project single rows at ratio 1."""
    wkv, gate, norm = weights
    if ratio == 2:
        rows = (hidden.float() @ wkv.float().T).reshape(-1, 2, wkv.size(0))
        logits = (hidden.float() @ gate.float().T).reshape_as(rows)
        rows = (rows * logits.softmax(1)).sum(1)
    elif ratio == 1:
        rows = (hidden @ wkv.T).float()
    else:
        raise ValueError("Unsupported compression ratio")
    return rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + eps) * norm.float()


def run(device, rank, world):
    checkpoint = os.getenv("RLK_IO_CHECKPOINT")
    cfg = (
        Dsv41Config.from_pretrained(checkpoint)
        if checkpoint
        else Dsv41Config.from_dict(release_config())
    )
    full_cpu = device == "cpu" and os.getenv("RLK_LOAD_BLOCKS") == "1"
    if device == "cpu" and not full_cpu:
        cfg = replace(
            cfg,
            hidden_size=64,
            head_dim=16,
            num_attention_heads=4,
            q_lora_rank=32,
            o_groups=2,
            o_lora_rank=16,
            vocab_size=128,
            n_routed_experts=16,
            moe_intermediate_size=32,
            qk_rope_head_dim=8,
        )
    depth = int(os.getenv("LAYERS", "2"))
    if not 1 <= depth <= cfg.num_hidden_layers:
        raise ValueError("Invalid text backbone depth")
    if os.getenv("RLK_FULL_DEPTH") == "1" and (
        not checkpoint or depth != cfg.num_hidden_layers or os.getenv("RLK_LOAD_BLOCKS") != "1"
    ):
        raise ValueError("Full depth requires every text block from the checkpoint")
    if cfg.n_routed_experts % world:
        raise ValueError("Expert count must be divisible by local world size")
    h, d, heads = cfg.hidden_size, cfg.head_dim, cfg.num_attention_heads
    t, groups, mid = int(os.getenv("RLK_CONTEXT", "16")), cfg.o_groups, cfg.moe_intermediate_size
    # Every completed compressed entry is selected. Long contexts need the learned indexer.
    if (
        t < 2
        or t % 2
        or t
        > min(
            cfg.sliding_window, cfg.index_topk, cfg.candidate_topk_blocks * cfg.candidate_block_size
        )
    ):
        raise ValueError("Require an even context within the window and both selection budgets")
    torch.manual_seed(42)

    # Replicate frozen tensors and tokens. Only routed experts are partitioned.
    def weight(*shape):
        return (torch.randn(*shape, device=device) / shape[-1] ** 0.5).bfloat16()

    def expert():
        return weight(2 * mid, h), weight(h, mid)

    def apply_expert(x, params):
        y = ExpertActivation.apply(x @ params[0].T, cfg.swiglu_limit)
        return y @ params[1].T

    def controller():
        return weight(24, 4 * h), torch.ones(3, device=device), torch.zeros(24, device=device)

    norm = torch.ones(h, device=device)
    idx = torch.arange(t, device=device)
    angle = idx.float()[:, None] * cfg.rope_theta ** (
        -torch.arange(0, cfg.qk_rope_head_dim, 2, device=device).float() / cfg.qk_rope_head_dim
    )

    plain = (angle.cos(), angle.sin())
    yarn = compressed_rope(cfg, idx) if any(cfg.compress_ratios[:depth]) else None

    def rotate(x, rope, positions, inverse=False):
        plain, tail = x[..., : -cfg.qk_rope_head_dim], x[..., -cfg.qk_rope_head_dim :]
        a, b = tail.float()[..., ::2], tail.float()[..., 1::2]
        c, s = (part[positions, None] for part in rope)
        if inverse:
            s = -s
        pairs = torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)
        return torch.cat((plain.bfloat16(), pairs.bfloat16()), -1)

    layers, params = [], []
    compressors = {}
    loader = None
    final_norm = norm
    if os.getenv("RLK_LOAD_BLOCKS") == "1":
        from weights import WindowWeights

        if not checkpoint or os.getenv("RLK_VERL_ZERO_DIFF") not in ("1", "preflight"):
            raise ValueError("Block loading requires checkpoint and 0diff or preflight mode")
        loader = WindowWeights(checkpoint, cfg, device, depth, rank)
        final_norm = loader.tensor("norm.weight").to(device)
    for i in range(depth):
        if i in cfg.kv_source_layer_ids:
            gate = weight(d, h) if cfg.compress_ratio(i) == 2 else None
            compressors[i] = loader.compressor(i) if loader else (weight(d, h), gate, norm[:d])
        a = torch.nn.Parameter(weight(16, h).float())
        b = torch.nn.Parameter(torch.zeros(cfg.q_lora_rank, 16, device=device))
        params.extend([a, b])
        if loader:
            layers.append((a, b, *loader.block(i)))
            continue
        layers.append(
            (
                a,
                b,
                controller(),
                controller(),
                weight(cfg.q_lora_rank, h),
                weight(heads * d, cfg.q_lora_rank),
                weight(d, h),
                weight(groups, cfg.o_lora_rank, heads * d // groups),
                weight(h, groups * cfg.o_lora_rank),
                weight(cfg.n_routed_experts, h),
                expert(),
                weight(t, 5 * h) if i in cfg.engram_layer_ids else None,
                (
                    norm,
                    norm,
                    norm[: cfg.q_lora_rank],
                    norm[:d],
                    norm.new_zeros(heads),
                    norm.new_zeros(cfg.n_routed_experts),
                ),
            )
        )
    if checkpoint:
        import json
        from pathlib import Path

        from safetensors import safe_open

        root = Path(checkpoint)
        mapping = json.loads((root / "quant_model_weights.safetensors.index.json").read_text())[
            "weight_map"
        ]

        def load_io(key):
            tensor = torch.empty(cfg.vocab_size, h, device=device, dtype=torch.bfloat16)
            if rank == 0:
                with safe_open(root / mapping[key], framework="pt", device="cpu") as f:
                    value = f.get_tensor(key)
                    if value.shape != tensor.shape or value.dtype != tensor.dtype:
                        raise ValueError(f"Expected BF16 {tensor.shape} for {key}")
                    tensor.copy_(value)
                print(f"loaded {key} {tensor.shape} from {root}", flush=True)
            return tensor

        head, embedding = load_io("head.weight"), load_io("embed.weight")
    else:
        head = embedding = weight(cfg.vocab_size, h)
    initial = torch.randn(t, 1, h, device=device).bfloat16().expand(-1, 4, -1).contiguous()
    if world > 1:
        # Seeded RNG implementations may vary with device index.
        def sync(item):
            if isinstance(item, tuple):
                for part in item:
                    sync(part)
            elif item is not None:
                dist.broadcast(item.detach(), 0)

        sync((*params, head) if loader else (*layers, head, initial))
        if not loader:
            sync(tuple(compressors.values()))
        if checkpoint:
            sync(embedding)
    torch.manual_seed(1000 + rank)
    lazy = full_cpu or (loader is not None and depth > 2)
    routed = [
        {}
        if lazy
        else {
            j: loader.expert(f"layers.{i}.ffn.experts.{j}") if loader else expert()
            for j in range(rank, cfg.n_routed_experts, world)
        }
        for i in range(depth)
    ]
    if loader and rank == 0:
        layout = "on-demand experts" if lazy else f"{len(routed[0])} experts/layer/rank"
        print(f"loaded {depth} blocks, {layout}, BF16 dequantized reference", flush=True)
        print(f"KV sources={list(compressors)} context={t} selected=all_causal", flush=True)
    optimizer = torch.optim.SGD(params, lr=0.01)

    def forward(tokens=None, adapters=None, *, cache=None, prefix=None):
        # Keep the live row at its absolute offset. Moving it to row zero can
        # change GEMM reduction order even when the tensor shape stays fixed.
        positions = idx
        decode = cache is not None and bool(cache)
        if cache is not None:
            if torch.is_grad_enabled() or prefix is None or not 1 <= prefix <= t:
                raise ValueError("KV cache requires no-grad and a valid prefix")
            if decode:
                if cache["length"] != prefix - 1:
                    raise ValueError("Non-contiguous decode")
                positions = idx.new_zeros(t)
                positions[prefix - 1] = prefix - 1
            cache["length"] = prefix
        streams, pre = initial, None
        if tokens is not None:
            streams = embedding[tokens[positions]].unsqueeze(1).expand(-1, 4, -1).contiguous()
        compressed = {}
        for i, (a, b, att, ffn, qa, qb, kv, oa, ob, router, shared, engram, extra) in enumerate(
            layers
        ):
            role = cfg.layer_role(i)
            rope = yarn if role.ratio else plain
            att_norm, ffn_norm, q_norm, k_norm, sink, bias = extra
            if adapters is not None:
                a, b = adapters[2 * i : 2 * i + 2]
            if loader and engram is not None:
                wkv, q_weight, k_weight = engram
                rows = loader.lookup(tokens, i) if rank == 0 else wkv.new_empty((t, wkv.size(1)))
                if world > 1:
                    dist.broadcast(rows, 0)
                streams = ops.engram_gate(streams, rows[positions] @ wkv.T, q_weight, k_weight)
            elif engram is not None:
                streams = ops.engram_gate(streams, engram[positions], norm, norm)
            x, post, comb, pre = ops.mhc_pre_delayed(streams, *att, pre, att_norm)
            q = (x @ qa.T).float() + x.float() @ a.T @ b.T
            q = ops._norm(q, q_norm, cfg.rms_norm_eps) @ qb.T
            q = q.reshape(t, heads, d).float()
            q = rotate(
                q * torch.rsqrt(q.square().mean(-1, keepdim=True) + cfg.rms_norm_eps),
                rope,
                positions,
            )
            k = rotate(ops._norm(x @ kv.T, k_norm, cfg.rms_norm_eps)[:, None], rope, positions)[
                :, 0
            ]
            if cache is not None:
                if decode:
                    cache[i][prefix - 1].copy_(k[prefix - 1])
                else:
                    cache[i] = torch.zeros_like(k)
                    cache[i][:prefix].copy_(k[:prefix])
                k = cache[i]
            indices, lengths = idx.expand(t, t), positions + 1
            if role.ratio:
                ratio = role.ratio
                if i == role.kv_source:
                    source = x
                    if cache is not None:
                        key = ("compressed_input", i)
                        if decode:
                            cache[key][prefix - 1].copy_(x[prefix - 1])
                        else:
                            cache[key] = torch.zeros_like(x)
                            cache[key][:prefix].copy_(x[:prefix])
                        source = cache[key]
                    pooled = compressed_rows(source, compressors[i], ratio, cfg.rms_norm_eps)
                    compressed[i] = rotate(pooled[:, None], rope, idx[::ratio])[:, 0]
                k = torch.cat((k, compressed[role.kv_source]))
                # Pack the causal window followed by completed compressed entries.
                col = torch.arange(k.size(0), device=device)[None]
                indices = torch.where(col < lengths[:, None], col, t + col - lengths[:, None])
                lengths = lengths + lengths // ratio
            y, _ = ops.sparse_attention(q, k, indices, lengths, sink, d**-0.5)
            y = rotate(y, rope, positions, inverse=True)
            y = torch.bmm(y.view(t, groups, -1).transpose(0, 1), oa.transpose(1, 2))
            streams = ops.mhc_post(y.transpose(0, 1).reshape(t, -1) @ ob.T, streams, post, comb)
            x, post, comb, pre = ops.mhc_pre_delayed(streams, *ffn, pre, ffn_norm)
            weights, ids = route_topk((x @ router.T).float(), bias, cfg.routed_scaling_factor)
            # Keep the backward collective even on ranks with no selected expert.
            local = x.float() * 0
            if lazy:
                # Only materialize local experts selected by this short sequence.
                active = sorted(set(ids.flatten().tolist()))
                local_ids = [j for j in active if j % world == rank]
                for j in local_ids:
                    if j not in routed[i]:
                        routed[i][j] = loader.expert(f"layers.{i}.ffn.experts.{j}")
            else:
                local_ids = routed[i].keys()
            for j in local_ids:
                pair = routed[i][j]
                coeff = (weights * (ids == j)).sum(-1, keepdim=True)
                local = local + coeff * apply_expert(x, pair).float()
            total = all_reduce(local) if world > 1 else local
            streams = ops.mhc_post(total + apply_expert(x, shared), streams, post, comb)
        return ops.hc_collapse(streams, pre, final_norm)

    if os.getenv("RLK_VERL_ZERO_DIFF") == "preflight":
        from verl_zero_diff import compare, generate

        replica = [p.detach().clone() for p in params]
        for step in (1, 2):
            optimizer.zero_grad()
            ids, rollout = generate(forward, head, replica, idx[:-1], len(idx), world)
            mask = torch.ones_like(rollout, dtype=torch.bool)
            with torch.no_grad():
                old, _ = ops.selected_logprob(forward(ids[:-1]), head, ids[1:])
                compare(rollout, old[-2:].reshape_as(rollout), mask, "preflight rollout")
            lp, _ = ops.selected_logprob(forward(ids[:-1]), head, ids[1:])
            compare(
                old[-2:].reshape_as(rollout),
                lp.detach()[-2:].reshape_as(rollout),
                mask,
                "preflight update",
            )
            (-lp[-2:].mean()).backward()
            for i, p in enumerate(params):
                if world > 1:
                    dist.all_reduce(p.grad)
                    p.grad.div_(world)
                if not torch.isfinite(p.grad).all() or ((step > 1 or i % 2) and not p.grad.any()):
                    raise RuntimeError(f"Bad preflight gradient on adapter {i}")
            optimizer.step()
            if not any(not torch.equal(p, replica[i]) for i, p in enumerate(params)):
                raise RuntimeError("Preflight update did not change parameters")
            for i, p in enumerate(params):
                q = replica[i]
                q.copy_(p.detach())
            print(
                f"preflight step={step} exact scores={rollout.tolist()} "
                f"experts={[len(x) for x in routed]}",
                flush=True,
            )
        print("PASS: checkpoint preflight with LoRA gradients (NLL, no verl)", flush=True)
        return
    if os.getenv("RLK_VERL_ZERO_DIFF") == "1":
        from verl_zero_diff import validate

        validate(forward, head, params, optimizer, idx, rank, world)
        return
    for step in range(2):
        optimizer.zero_grad()
        hidden = forward()
        lp, _ = ops.selected_logprob(hidden, head, idx)
        loss = -lp.mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss")
        loss.backward()
        for index, p in enumerate(params):
            if world > 1:
                dist.all_reduce(p.grad)
                p.grad.div_(world)
            if not torch.isfinite(p.grad).all() or ((step or index % 2) and not p.grad.any()):
                raise RuntimeError("Invalid LoRA gradient")
        optimizer.step()
        if rank == 0:
            print(
                f"device={device} EP={world} layers={depth} step={step + 1} "
                f"synthetic_loss={loss.item():.6f}",
                flush=True,
            )
    for p in params:
        if world > 1:
            ref = p.detach().clone()
            dist.broadcast(ref, 0)
            torch.testing.assert_close(p, ref)
    if rank == 0:
        print("PASS: synthetic two-step LoRA and expert parallelism", flush=True)


if __name__ == "__main__":
    device = sys.argv[1]
    torch.set_num_threads(1)
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("LOCAL_RANK", "0"))
    if world != int(os.getenv("LOCAL_WORLD_SIZE", "1")):
        raise ValueError("Single node only")
    if device == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_device(rank)
    elif device != "cpu":
        raise ValueError(device)
    if world > 1:
        dist.init_process_group("hccl" if device == "npu" else "gloo", timeout=timedelta(minutes=5))
    try:
        run(device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
