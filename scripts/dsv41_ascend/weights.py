# SPDX-License-Identifier: Apache-2.0
"""BF16 reference loading for Ascend DSv4.1 text blocks."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from rl_engine.models.deepseek_v41.engram import (
    NgramHasher,
    build_compressed_token_map,
    ngram_windows,
)


class WindowWeights:
    def __init__(self, path, cfg, device, depth, rank=0):
        self.root = Path(path)
        self.cfg = cfg
        self.device = device
        self.index = json.loads(
            (self.root / "quant_model_weights.safetensors.index.json").read_text()
        )["weight_map"]
        self.headers = {}
        self.arrays = {}
        self.cache = {}
        if depth > 1 and rank == 0:
            token_map, _ = build_compressed_token_map(self.root / "tokenizer.json")
            self.hasher = NgramHasher(cfg, token_map, device="cpu")
            for layer in cfg.engram_layer_ids:
                if layer < depth:
                    self.cache[layer] = {}
                    for key in ("weight", "scale"):
                        self.arrays[layer, key] = self.layout(f"layers.{layer}.engram.embed." + key)

    def compressor(self, layer):
        prefix = f"layers.{layer}.attn.compressor."
        gate = self.linear(prefix + "wgate") if self.cfg.compress_ratio(layer) == 2 else None
        return (
            self.linear(prefix + "wkv"),
            gate,
            self.tensor(prefix + "norm.weight").to(self.device),
        )

    def layout(self, key):
        path = self.root / self.index[key]
        if path not in self.headers:
            with path.open("rb") as f:
                length = int.from_bytes(f.read(8), "little")
                if not 0 < length < 100_000_000:
                    raise ValueError(f"Bad safetensors header {path}")
                self.headers[path] = (length + 8, json.loads(f.read(length)))
        offset, header = self.headers[path]
        entry = header[key]
        dtype = {"I8": "i1", "BF16": "<u2", "F32": "<f4", "F8_E8M0": "u1"}[entry["dtype"]]
        start, end = entry["data_offsets"]
        if start < 0 or end - start != np.prod(entry["shape"]) * np.dtype(dtype).itemsize:
            raise ValueError(f"Bad tensor size {key}")
        return path, dtype, offset + start, tuple(entry["shape"])

    def tensor(self, key):
        path, dtype, offset, shape = self.layout(key)
        with path.open("rb") as f:
            f.seek(offset)
            a = np.fromfile(f, dtype=dtype, count=int(np.prod(shape))).reshape(shape)
        if a.dtype == np.uint16:
            return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16)
        return torch.from_numpy(a)

    def linear(self, name):
        w = self.tensor(name + ".weight")
        if w.dtype == torch.int8:
            scale = self.tensor(name + ".weight_scale")
            offset = self.tensor(name + ".weight_offset")
            if offset.any() or not torch.isfinite(scale).all() or scale.shape[1:] != (1,):
                raise ValueError(f"Expected symmetric per-output-channel scale for {name}")
            if w.size(0) * 2 == scale.size(0):
                # Signed int4, low nibble first, consecutive output rows.
                w = torch.stack(((w << 4) >> 4, w >> 4), dim=1).flatten(0, 1)
                bias = self.tensor(name + ".scale_bias").sum(1)
                expected = 8 * scale[:, 0] * w.sum(1, dtype=torch.int32)
                if not torch.allclose(bias, expected, rtol=1e-5, atol=1e-5):
                    raise ValueError(f"Packed weight checksum failed for {name}")
            if w.size(0) != scale.size(0):
                raise ValueError(f"Scale shape mismatch for {name}")
            w = (w.float() * scale).bfloat16()
        return w.to(self.device)

    def expert(self, name):
        gate, up = (self.linear(name + "." + k) for k in ("w1", "w3"))
        return torch.cat((gate, up)), self.linear(name + ".w2")

    def block(self, i):
        p = f"layers.{i}."

        def value(k):
            return self.tensor(p + k).to(self.device)

        def controller(part):
            return tuple(value(f"hc_{part}_{k}") for k in ("fn", "scale", "base"))

        qa, qb, kv, oa, ob = (
            self.linear(p + "attn." + k) for k in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")
        )
        oa = oa.reshape(self.cfg.o_groups, self.cfg.o_lora_rank, -1)
        extra = tuple(
            value(k)
            for k in (
                "attn_norm.weight",
                "ffn_norm.weight",
                "attn.q_norm.weight",
                "attn.kv_norm.weight",
                "attn.attn_sink",
                "ffn.gate.bias",
            )
        )
        engram = None
        if i in self.cfg.engram_layer_ids:
            engram = tuple(value("engram." + k) for k in ("wkv.weight", "q_weight", "k_weight"))
        return (
            controller("attn"),
            controller("ffn"),
            qa,
            qb,
            kv,
            oa,
            ob,
            value("ffn.gate.weight"),
            self.expert(p + "ffn.shared_experts"),
            engram,
            extra,
        )

    def read_rows(self, key, needed):
        path, dtype, offset, (_, cols) = self.arrays[key]
        width = cols * np.dtype(dtype).itemsize
        with path.open("rb") as f, ThreadPoolExecutor(max_workers=8) as pool:

            def read(row):
                return os.pread(f.fileno(), width, offset + row * width)

            data = b"".join(pool.map(read, needed))
        return np.frombuffer(data, dtype=dtype).reshape(len(needed), cols)

    def lookup(self, tokens, layer):
        ids = tokens.detach().cpu()
        windows = ngram_windows([ids], [torch.arange(ids.numel())], self.cfg.engram_max_ngram_size)
        cache = self.cache[layer]
        rows = self.hasher(windows)[:, self.cfg.engram_layer_ids.index(layer)].numpy().reshape(-1)
        if rows.min() < 0 or rows.max() >= self.arrays[layer, "weight"][3][0]:
            raise IndexError("Engram row outside table")
        needed = [int(i) for i in np.unique(rows) if int(i) not in cache]
        if needed:
            raw = self.read_rows((layer, "weight"), needed).astype(np.float32)
            exponents = self.read_rows((layer, "scale"), needed).astype(np.int32)
            if (exponents == 255).any():
                raise ValueError("Invalid E8M0 scale")
            values = np.ldexp(raw.reshape(len(needed), -1, 32), exponents[:, :, None] - 127)
            cache.update({key: values[i].reshape(-1) for i, key in enumerate(needed)})
        return (
            torch.from_numpy(np.stack([cache[int(i)] for i in rows]))
            .reshape(len(ids), -1)
            .to(device=self.device, dtype=torch.bfloat16)
        )
