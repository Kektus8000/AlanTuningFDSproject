#!/usr/bin/env python3
"""Verify Experiment 6's exact original-budget deep-narrow parameter count."""
from model import MiniPLE, MiniPLEConfig

cfg = MiniPLEConfig(vocab_size=32_768, max_seq_len=2_048)
model = MiniPLE(cfg)
count = model.num_parameters()
print(f"architecture_version: {cfg.architecture_version}")
print(f"layers: {cfg.n_layers}")
print(f"d_model: {cfg.d_model}")
print(f"d_ff: {cfg.d_ff}")
print(f"query_heads: {cfg.n_heads}; kv_heads: {cfg.n_kv_heads}")
print(f"PLE dimension: {cfg.ple_dim}")
print(f"trainable_parameters: {count:,}")
assert count == 146_225_496, f"Expected 146,225,496, got {count:,}"
assert 131_846_415 <= count <= 161_145_617
print("EXPERIMENT 6 PARAMETER CHECK: PASS")
