#!/usr/bin/env python3
"""Instantiate the Experiment 4 architecture on meta and enforce the project band."""
from model import MiniPLE, MiniPLEConfig

MIN_PARAMS = 131_846_415
MAX_PARAMS = 161_145_617
EXPECTED_PARAMS = 159_767_056

cfg = MiniPLEConfig()
import torch
with torch.device('meta'):
    model = MiniPLE(cfg)
count = model.num_parameters()
# Cross-check the unmodified GitHub baseline FFN width against its published count.
base_cfg = MiniPLEConfig(d_ff=3_072)
with torch.device('meta'):
    base_model = MiniPLE(base_cfg)
base_count = base_model.num_parameters()
assert cfg.architecture_version == 5
assert (cfg.n_layers, cfg.d_model, cfg.d_ff) == (18, 640, 3648)
assert (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim) == (8, 2, 64)
assert cfg.attention_pattern == "GGLLLGLLLGLLLGLLLG"
assert base_count == 146_496_016, base_count
assert count == EXPECTED_PARAMS, (count, EXPECTED_PARAMS)
assert MIN_PARAMS <= count <= MAX_PARAMS, count
print(f"architecture_version: {cfg.architecture_version}")
print(f"layers: {cfg.n_layers}")
print(f"d_model: {cfg.d_model}")
print(f"d_ff: {cfg.d_ff}")
print(f"attention: {cfg.n_heads} query / {cfg.n_kv_heads} KV / head_dim={cfg.head_dim}")
print(f"attention_pattern: {cfg.attention_pattern} ({cfg.attention_pattern.count('G')} global, {cfg.attention_pattern.count('L')} local)")
print(f"GitHub original FFN=3072 parameter cross-check: {base_count:,}")
print(f"trainable parameters: {count:,}")
print(f"project band: {MIN_PARAMS:,}–{MAX_PARAMS:,}")
print(f"headroom: {MAX_PARAMS-count:,}")
print("PARAMETER BUDGET: PASS")
