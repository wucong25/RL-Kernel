# SPDX-License-Identifier: Apache-2.0
"""Single-node RL-Kernel short-context actor and autoregressive rollout with verl."""

import os

import torch
import torch.distributed as dist
from rl_engine.models.deepseek_v41 import ascend as ops


def compare(reference, actual, mask, label):
    if reference.shape != actual.shape or reference.shape != mask.shape or not mask.any():
        raise ValueError(f"{label}: invalid response shape or empty mask")
    if reference.dtype != torch.float32 or actual.dtype != torch.float32:
        raise TypeError("Expected FP32 log probabilities")
    a, b = reference[mask], actual[mask]
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError(f"{label}: nonfinite log probability")
    mismatch = a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)
    if mismatch.any():
        first = mismatch.nonzero()[0].item()
        raise RuntimeError(
            f"{label}: mismatches={mismatch.sum().item()}/{a.numel()} first={first} "
            f"reference={a[first].item()} actual={b[first].item()} "
            f"max_abs={(a - b).abs().max().item()}"
        )
    return mismatch.sum().item()


@torch.no_grad()
def generate(forward, head, adapters, prompt, size, world):
    # Fixed physical shapes for both paths. Future positions contain only padding.
    ids = prompt.new_zeros(size + 1)
    ids[: len(prompt)] = prompt
    log_probs = []
    cache = {} if os.getenv("RLK_KV_DECODE") == "1" else None
    for pos in range(len(prompt), size + 1):
        row = pos - 1
        hidden = forward(ids[:-1], adapters, cache=cache, prefix=pos)
        logits = ops.head_logits(hidden, head)
        token = logits[row].argmax().reshape(1)
        if world > 1:
            dist.broadcast(token, 0)
        ids[pos] = token[0]
        # Independent decode score, never reuse the actor's selected logprob.
        log_probs.append(logits[row, token[0]] - logits.logsumexp(-1)[row])
    return ids, torch.stack(log_probs).reshape(1, -1)


def validate(forward, head, params, optimizer, idx, rank, world):
    from omegaconf import OmegaConf

    from verl import DataProto
    from verl.utils.debug.metrics import calculate_debug_metrics
    from verl.workers.utils.losses import ppo_loss
    from verl.workers.utils.padding import no_padding_2_padding

    config = OmegaConf.create(
        dict(
            clip_ratio=0.2,
            clip_ratio_low=None,
            clip_ratio_high=None,
            global_batch_info={},
            policy_loss={"loss_mode": "vanilla"},
            loss_agg_mode="token-mean",
            use_kl_loss=False,
            loss_scale_factor=None,
        )
    )
    response_size = int(os.getenv("RLK_RESPONSE_TOKENS", "4"))
    if not 2 <= response_size <= len(idx):
        raise ValueError("Expected 2 to context-size response tokens")
    prompt = idx[: len(idx) + 1 - response_size]
    if rank == 0:
        print(
            f"cached_decode={os.getenv('RLK_KV_DECODE') == '1'} prompt={len(prompt)} "
            f"response={response_size} actor=full_sequence",
            flush=True,
        )
    replica = [p.detach().clone() for p in params]
    for step in (1, 2):
        if rank == 0:
            print(f"starting step={step} layers={len(params) // 2} phase=rollout", flush=True)
        optimizer.zero_grad()
        ids, rollout = generate(forward, head, replica, prompt, len(idx), world)
        responses = ids[len(prompt) :].reshape(1, -1)
        mask = torch.ones_like(responses, dtype=torch.bool)
        data = DataProto.from_dict(
            tensors=dict(
                input_ids=ids[None],
                prompts=prompt[None],
                attention_mask=torch.ones_like(ids[None]),
                responses=responses,
                response_mask=mask,
                rollout_log_probs=rollout,
                advantages=torch.ones_like(rollout),
            )
        )

        def actor(batch):
            tokens = batch["input_ids"][0]
            hidden = forward(tokens[:-1])
            score, _ = ops.selected_logprob(hidden, head, tokens[1:])
            # verl expects a score per input position, including the unused last row.
            return torch.cat((score, score.new_zeros(1)))

        if rank == 0:
            print(f"starting step={step} phase=recompute", flush=True)
        with torch.no_grad():
            old = no_padding_2_padding(actor(data.batch), data.batch)
            data.batch["old_log_probs"] = old
        flat = actor(data.batch)
        current = no_padding_2_padding(flat, data.batch)
        # Compare FP32 bits on CPU before clipping to avoid device-specific casts.
        compare(rollout.cpu(), old.cpu(), mask.cpu(), "rollout vs recompute")
        update_count = compare(old.cpu(), current.detach().cpu(), mask.cpu(), "recompute vs update")
        for key, value in (
            ("dp_size", 1),
            ("batch_num_tokens", response_size),
            ("global_batch_size", 1),
        ):
            data.batch.set_non_tensor(key, value)
        loss, actor_metrics = ppo_loss(config, {"log_probs": flat}, data.batch)
        worker_count = actor_metrics["actor/old_logprobs_mismatch_count"].aggregate()
        if worker_count != update_count:
            raise RuntimeError(
                f"Worker mismatches={worker_count}, bitwise mismatches={update_count}"
            )
        metrics = calculate_debug_metrics(data.to("cpu"))
        count = metrics["training/rollout_logprobs_mismatch_count"]
        if count or metrics["training/rollout_probs_diff_valid"] != 1:
            raise RuntimeError(f"Invalid verl metrics: {metrics}")
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite policy loss")
        if rank == 0:
            print(f"starting step={step} phase=backward", flush=True)
        loss.backward()
        for i, p in enumerate(params):
            if world > 1:
                dist.all_reduce(p.grad)
                p.grad.div_(world)
            if not torch.isfinite(p.grad).all() or ((step > 1 or i % 2) and not p.grad.any()):
                raise RuntimeError(f"Invalid gradient on adapter {i}")
        optimizer.step()
        if not any(not torch.equal(p, replica[i]) for i, p in enumerate(params)):
            raise RuntimeError("No LoRA update")
        for i, p in enumerate(params):
            q = replica[i]
            q.copy_(p.detach())
            if world > 1:
                dist.broadcast(q, 0)
                if not torch.equal(q, p.detach()):
                    raise RuntimeError("LoRA replicas diverged")
        if rank == 0:
            print(
                f"step={step} tokens={mask.sum().item()} EP={world} "
                f"training/rollout_logprobs_mismatch_count={count} "
                f"actor/old_logprobs_mismatch_count={update_count} "
                f"loss={loss.item()} mean_logp={old.mean().item()}",
                flush=True,
            )
    if rank == 0:
        print(
            f"PASS: RL-Kernel layers={len(params) // 2} rollout / recompute / PPO 0diff",
            flush=True,
        )
