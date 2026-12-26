#!/usr/bin/env python3
"""Verify Experiment 1's original 146.2M deep-narrow parameter count."""
from model import MiniPLE, MiniPLEConfig

cfg = MiniPLEConfig(vocab_size=32_768, max_seq_len=2_048)
model = MiniPLE(cfg)
count = model.num_parameters()
print(f"architecture_version: {cfg.architecture_version}")
print(f"layers: {cfg.n_layers}; d_model: {cfg.d_model}; d_ff: {cfg.d_ff}")
print(f"trainable_parameters: {count:,}")
assert count == 146_225_496, f"Expected 146,225,496, got {count:,}"
assert 131_846_415 <= count <= 161_145_617
print("PARAMETER BUDGET: PASS")
