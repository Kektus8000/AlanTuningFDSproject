#!/usr/bin/env python3
"""Instantiate the proposed dense model and verify the GitHub parameter band."""
from model import MiniPLE, MiniPLEConfig

MIN_PARAMS = 131_846_415
MAX_PARAMS = 161_145_617

cfg = MiniPLEConfig(vocab_size=32_768)
model = MiniPLE(cfg)
count = model.num_parameters()
print(f"architecture_version: {cfg.architecture_version}")
print(f"layers: {cfg.n_layers}")
print(f"d_model: {cfg.d_model}")
print(f"d_ff: {cfg.d_ff}")
print(f"n_heads / n_kv_heads: {cfg.n_heads} / {cfg.n_kv_heads}")
print(f"PLE dim: {cfg.ple_dim}")
print(f"vocabulary: {cfg.vocab_size}")
print(f"trainable parameters: {count:,} ({count / 1e6:.6f}M)")
print(f"allowed band: {MIN_PARAMS:,}–{MAX_PARAMS:,}")
assert MIN_PARAMS <= count <= MAX_PARAMS, "Parameter count violates project band"
print("PARAMETER BUDGET: PASS")
