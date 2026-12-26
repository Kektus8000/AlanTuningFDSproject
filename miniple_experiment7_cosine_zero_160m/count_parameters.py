#!/usr/bin/env python3
"""Verify Experiment 7 retains the exact Experiment 3 160M architecture."""
from model import MiniPLE, MiniPLEConfig

EXPECTED_PARAMS = 160_381_272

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
print(f"expected exact count: {EXPECTED_PARAMS:,}")
assert count == EXPECTED_PARAMS, (
    f"Wrong architecture/parameter count: expected {EXPECTED_PARAMS:,}, got {count:,}"
)
assert cfg.n_layers == 24 and cfg.d_model == 576 and cfg.d_ff == 2432
assert cfg.n_heads == 9 and cfg.n_kv_heads == 3 and cfg.ple_dim == 64
assert cfg.vocab_size == 32_768
print("EXPERIMENT 7 MODEL CONFIGURATION: PASS")
