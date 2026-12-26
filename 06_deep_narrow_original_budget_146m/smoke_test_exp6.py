#!/usr/bin/env python3
"""Small CPU/CUDA forward-backward smoke test for Experiment 6.

Uses the project's attention_sinks module when available. If absent, installs a
small SDPA-only fallback for this smoke test; this fallback is not used in the
actual trainer or launcher.
"""
from __future__ import annotations

import sys
import types

try:
    import attention_sinks  # noqa: F401
except ImportError:
    import torch.nn.functional as F

    sinks = types.ModuleType("attention_sinks")
    sinks.FLASH_ATTN_AVAILABLE = False
    sinks.cached_attention_with_sink = lambda *args, **kwargs: None
    sinks.flash_attention_with_sink = lambda *args, **kwargs: None

    def sdpa_attention_with_sink(q, k, v, sink_logits, *, mask=None, dropout_p=0.0):
        # This smoke test validates model shape/gradient plumbing, not sink semantics.
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=dropout_p, is_causal=False
        )

    sinks.sdpa_attention_with_sink = sdpa_attention_with_sink
    sys.modules["attention_sinks"] = sinks

import torch
from model import MiniPLE, MiniPLEConfig


def main():
    torch.manual_seed(17)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = MiniPLEConfig(
        architecture_version=6,
        vocab_size=128,
        max_seq_len=32,
        n_layers=2,
        d_model=96,
        d_ff=128,
        n_heads=3,
        n_kv_heads=1,
        head_dim=32,
        local_window=16,
        attention_pattern="GL",
        ple_dim=16,
        attn_backend="sdpa",
        loss_backend="chunked",
        ce_chunk_size=32,
        gradient_checkpointing=True,
    )
    model = MiniPLE(cfg).to(device).train()
    x = torch.randint(0, cfg.vocab_size, (2, 24), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 24), device=device)
    loss = model(x, y)
    loss.backward()
    if not torch.isfinite(loss):
        raise AssertionError(f"non-finite loss: {loss.item()}")
    bad = [name for name, p in model.named_parameters()
           if p.grad is not None and not torch.isfinite(p.grad).all()]
    if bad:
        raise AssertionError(f"non-finite gradients: {bad[:8]}")
    print("EXPERIMENT 6 SMOKE TEST PASSED")
    print("device:", device)
    print("small-model parameters:", model.num_parameters())
    print("loss:", float(loss.detach()))


if __name__ == "__main__":
    main()
