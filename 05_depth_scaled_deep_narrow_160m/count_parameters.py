#!/usr/bin/env python3
"""Verify depth scaling adds no learned parameters and stays in the project band."""
from model import MiniPLE, MiniPLEConfig

cfg = MiniPLEConfig(vocab_size=32_768, max_seq_len=2_048)
model = MiniPLE(cfg)
count = model.num_parameters()
expected = 160_381_272
print(f"architecture_version: {cfg.architecture_version}")
print(f"layers: {cfg.n_layers}")
print(f"d_model: {cfg.d_model}")
print(f"d_ff: {cfg.d_ff}")
print(f"depth_residual_scaling: {cfg.depth_residual_scaling}")
print(f"depth_residual_scale_power: {cfg.depth_residual_scale_power}")
print(f"first_layer_scale: {model.blocks[0].residual_scale:.8f}")
print(f"last_layer_scale: {model.blocks[-1].residual_scale:.8f}")
print(f"trainable_parameters: {count:,}")
if count != expected:
    raise SystemExit(f"Parameter count changed unexpectedly: {count:,} != {expected:,}")
if not 131_846_415 <= count <= 161_145_617:
    raise SystemExit("Parameter count falls outside the project band")
print("PARAMETER BUDGET: PASS")
