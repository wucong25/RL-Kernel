#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
device=${2:-cpu}
case "$device" in
  cpu) export TORCH_DEVICE_BACKEND_AUTOLOAD=0; count=1 ;;
  npu) count=${NPROC_PER_NODE:-16} ;;
  *) echo "Expected cpu or npu" >&2; exit 2 ;;
esac
py=${PYTHON:-python3}
entry="$here/reference.py"
export RLK_KV_DECODE=1
export LAYERS=${LAYERS:-2}
case ${1:-} in
  ops) entry="$here/check_ops.py" ;;
  smoke)
    unset RLK_IO_CHECKPOINT
    export RLK_LOAD_BLOCKS=0 RLK_FULL_DEPTH=0 RLK_VERL_ZERO_DIFF=1
    ;;
  preflight|full)
    : "${RLK_IO_CHECKPOINT:?Set RLK_IO_CHECKPOINT to the Ascend W4A8 checkpoint}"
    export LAYERS=40 RLK_LOAD_BLOCKS=1 RLK_FULL_DEPTH=1
    if [[ $1 == preflight ]]; then
      export RLK_CONTEXT=4 RLK_VERL_ZERO_DIFF=preflight
    else
      export RLK_CONTEXT=${RLK_CONTEXT:-8} RLK_RESPONSE_TOKENS=${RLK_RESPONSE_TOKENS:-4}
      export RLK_VERL_ZERO_DIFF=1
    fi
    ;;
  *) echo "Usage: $0 {ops|smoke|preflight|full} [cpu|npu]" >&2; exit 2 ;;
esac
if [[ $count == 1 ]]; then
    exec "$py" "$entry" "$device"
fi
exec "$py" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$count" "$entry" "$device"
