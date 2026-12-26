# DeepSeek-V4.1 on Ascend

This single-node reference checks short-context log probabilities across greedy
rollout with a KV cache, full-sequence recomputation and the forward pass used for
a verl PPO update. It trains rank-16 LoRA adapters on the query input projections
for two steps, copying the updated adapters to a separate rollout replica between
steps. The replicas share frozen base weights. The test compares the FP32 bits of
every valid response score and rejects nonfinite scores, empty masks and missing
updates.

## Run from the repository root

Use a PyTorch environment with NumPy and RL-Kernel's Python dependencies.
For PPO install verl (tested with release/v0.10.0 at 8b180212) and its dependencies,
or add a compatible checkout to PYTHONPATH. For Ascend, activate CANN and the
matching torch_npu environment first. Set PYTHON to select a Python executable.

```bash
bash scripts/dsv41_ascend/run.sh ops cpu
PYTHONPATH=. python3 scripts/dsv41_ascend/check_zero_diff.py
LAYERS=40 RLK_CONTEXT=8 RLK_RESPONSE_TOKENS=4 bash scripts/dsv41_ascend/run.sh smoke cpu
```

The CPU smoke test uses random weights and reduced dimensions. The default
depth is two. On NPU the smoke test uses full dimensions and random weights,
so keep the default depth for that test.

For checkpoint tests, set RLK_IO_CHECKPOINT to a local Ascend W4A8 directory
with config.json, tokenizer.json, quant_model_weights.safetensors.index.json
and its shards. The loader uses Linux positional reads for Engram tables.
These tests need substantial memory and storage bandwidth.

```bash
export RLK_IO_CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-W4A8
bash scripts/dsv41_ascend/run.sh preflight cpu
NPROC_PER_NODE=16 bash scripts/dsv41_ascend/run.sh full npu
```

Preflight uses two response tokens per step and NLL updates without verl.
Full uses all 40 text blocks, 16 local ranks by default, four response tokens
per step and verl's worker PPO loss with unit advantages. Check the process
exit status and both mismatch counts on both steps. A zero count only applies
to the tokens and execution paths tested.

## Scope

The harness dequantizes frozen weights to BF16 and loads selected experts on
demand. It handles shared compressed KV, YaRN, and both Engram tables.
The short context fits within the sliding window and the selection budgets,
so every causal compressed entry is included. This bypasses learned long-context
index selection. The reference keeps fixed physical row positions in decode.

The harness exercises eager PyTorch operators. Native W4A8 inference, vLLM
rollout, distributed Ray training, vision and speculative prediction are outside
its coverage. The production DSv4 engine still depends on CUDA kernels.
