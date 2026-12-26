#!/usr/bin/env python3
"""Count the unchanged dense v4 MiniPLE architecture for the project budget."""
from model import MiniPLE, MiniPLEConfig

cfg = MiniPLEConfig(vocab_size=32_768, max_seq_len=2_048)
model = MiniPLE(cfg)
count = model.num_parameters()
print(f"architecture_version: {cfg.architecture_version}")
print(f"layers: {cfg.n_layers}")
print(f"d_model: {cfg.d_model}")
print(f"d_ff: {cfg.d_ff}")
print(f"ple_dim: {cfg.ple_dim}")
print(f"trainable_parameters: {count:,}")
if count != 160_381_272:
    raise SystemExit(f"Unexpected parameter count: {count:,}")
if not 131_846_415 <= count <= 161_145_617:
    raise SystemExit("Parameter count falls outside the project band")
print("PARAMETER BUDGET: PASS")
