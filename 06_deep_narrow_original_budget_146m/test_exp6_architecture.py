#!/usr/bin/env python3
"""Architecture guard tests for Experiment 6."""
from model import MiniPLEConfig

cfg = MiniPLEConfig()
assert cfg.architecture_version == 6
assert cfg.n_layers == 24
assert cfg.d_model == 576
assert cfg.d_ff == 1920
assert cfg.n_heads == 9 and cfg.n_kv_heads == 3
assert cfg.attention_pattern == "GLL" * 8
assert cfg.ple_dim == 64

# A 160M Experiment-3 checkpoint must not silently resume into Experiment 6.
old = {
    "architecture_version": 4,
    "vocab_size": 32768,
    "max_seq_len": 2048,
    "n_layers": 24,
    "d_model": 576,
    "d_ff": 2432,
    "n_heads": 9,
    "n_kv_heads": 3,
    "head_dim": 64,
    "local_window": 256,
    "attention_pattern": "GLL" * 8,
    "global_nope": True,
    "ple_dim": 64,
    "dropout": 0.0,
    "rope_base": 10000.0,
    "rms_eps": 1e-6,
    "attn_backend": "auto",
    "loss_backend": "auto",
    "ce_chunk_size": 2048,
    "gradient_checkpointing": False,
}
try:
    MiniPLEConfig.from_checkpoint(old)
except ValueError:
    pass
else:
    raise AssertionError("Experiment 6 incorrectly accepted the Experiment 3 checkpoint")
print("EXPERIMENT 6 ARCHITECTURE TESTS PASSED")
