#!/usr/bin/env python3
"""Small forward/backward smoke test for depth-dependent residual scaling."""
from dataclasses import replace
import math
import torch
from model import MiniPLE, MiniPLEConfig


def main():
    torch.manual_seed(1234)
    common = dict(
        vocab_size=256,
        max_seq_len=32,
        n_layers=4,
        d_model=64,
        d_ff=128,
        n_heads=2,
        n_kv_heads=1,
        head_dim=32,
        local_window=16,
        attention_pattern="GLLG",
        ple_dim=8,
        attn_backend="sdpa",
        loss_backend="chunked",
        ce_chunk_size=64,
    )
    scaled_cfg = MiniPLEConfig(**common)
    scaled = MiniPLE(scaled_cfg)
    unscaled = MiniPLE(MiniPLEConfig(**common, depth_residual_scaling=False))

    expected = [1.0 / math.sqrt(i + 1) for i in range(4)]
    actual = [b.residual_scale for b in scaled.blocks]
    assert all(abs(a - e) < 1e-12 for a, e in zip(actual, expected)), (actual, expected)
    assert all(b.residual_scale == 1.0 for b in unscaled.blocks)

    # The feature adds no parameters/buffers and changes no state-dict tensor shapes.
    assert scaled.num_parameters() == unscaled.num_parameters()
    assert set(scaled.state_dict()) == set(unscaled.state_dict())
    for key in scaled.state_dict():
        assert scaled.state_dict()[key].shape == unscaled.state_dict()[key].shape

    tokens = torch.randint(0, 256, (2, 32))
    labels = torch.randint(0, 256, (2, 32))
    loss = scaled(tokens, labels)
    loss.backward()
    assert torch.isfinite(loss)
    bad = [
        name for name, p in scaled.named_parameters()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert not bad, f"Non-finite gradients: {bad}"

    # Also exercise non-reentrant gradient checkpointing on the same small model.
    ckpt_cfg = replace(scaled_cfg, gradient_checkpointing=True)
    ckpt_model = MiniPLE(ckpt_cfg)
    ckpt_loss = ckpt_model(tokens, labels)
    ckpt_loss.backward()
    assert torch.isfinite(ckpt_loss)
    ckpt_bad = [
        name for name, p in ckpt_model.named_parameters()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert not ckpt_bad, f"Non-finite checkpointed gradients: {ckpt_bad}"

    # A Dynamo compile/eager-backend pass checks the static per-block scalar path.
    for parameter in scaled.parameters():
        parameter.grad = None
    compiled = torch.compile(scaled, backend="eager", dynamic=False)
    compiled_loss = compiled(tokens, labels)
    compiled_loss.backward()
    assert torch.isfinite(compiled_loss)

    # Version checks prevent accidental resume from the unscaled v4 experiment.
    try:
        MiniPLEConfig.from_checkpoint({"architecture_version": 4})
    except ValueError:
        pass
    else:
        raise AssertionError("Unscaled v4 checkpoints must be rejected")
    MiniPLEConfig.from_checkpoint({**scaled_cfg.__dict__})

    print("DEPTH-SCALED RESIDUAL SMOKE TEST PASSED")
    print("layer scales:", [round(x, 8) for x in actual])
    print("learnable parameters:", scaled.num_parameters())
    print("loss:", float(loss.detach()))
    print("gradient checkpointing: passed")
    print("torch.compile eager-backend forward/backward: passed")
    print("gradients finite: yes")


if __name__ == "__main__":
    main()
