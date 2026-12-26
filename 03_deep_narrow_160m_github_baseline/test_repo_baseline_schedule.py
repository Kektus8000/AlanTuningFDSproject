#!/usr/bin/env python3
"""Verify the repo-main PR#360 softmax and WSD LR schedule boundaries."""
from __future__ import annotations

import ast
import math
from pathlib import Path

from sampled_softmax import (
    PR360_CANDIDATE_COUNTS,
    PR360_FRACTIONS,
    pr360_candidate_count,
    schedule_transitions,
)

TRAIN = Path(__file__).with_name("train.py")
tree = ast.parse(TRAIN.read_text())
wsd_node = next(
    node for node in tree.body
    if isinstance(node, ast.FunctionDef) and node.name == "wsd_lr"
)
module = ast.Module(body=[wsd_node], type_ignores=[])
ns = {"math": math}
exec(compile(module, str(TRAIN), "exec"), ns)
wsd_lr = ns["wsd_lr"]

assert PR360_CANDIDATE_COUNTS == (10_240, 14_336, 24_576)
assert PR360_FRACTIONS == (0.57, 0.81, 0.93)

# 18,310 steps and 70% stage-1 cutoff (12,817): because baseline default
# full_softmax_at_decay=True, exact full softmax starts before the 81% phase.
transitions = schedule_transitions(18_310, 32_768, full_start_step=12_817)
assert transitions == [(0, 10_240), (10_437, 14_336), (12_817, 0)], transitions

assert pr360_candidate_count(0, 18_310, 32_768, full_start_step=12_817) == 10_240
assert pr360_candidate_count(10_436, 18_310, 32_768, full_start_step=12_817) == 10_240
assert pr360_candidate_count(10_437, 18_310, 32_768, full_start_step=12_817) == 14_336
assert pr360_candidate_count(12_816, 18_310, 32_768, full_start_step=12_817) == 14_336
assert pr360_candidate_count(12_817, 18_310, 32_768, full_start_step=12_817) == 0

# 10M warmup at 163,840 tokens/update -> 62 warmup optimizer steps.
assert math.isclose(wsd_lr(0, 18_310, 12_817, 6e-4, 62), 6e-4 / 62, rel_tol=1e-12)
assert math.isclose(wsd_lr(61, 18_310, 12_817, 6e-4, 62), 6e-4, rel_tol=1e-12)
assert math.isclose(wsd_lr(62, 18_310, 12_817, 6e-4, 62), 6e-4, rel_tol=1e-12)
assert math.isclose(wsd_lr(12_816, 18_310, 12_817, 6e-4, 62), 6e-4, rel_tol=1e-12)
assert math.isclose(wsd_lr(12_817, 18_310, 12_817, 6e-4, 62), 6e-4, rel_tol=1e-12)
assert math.isclose(wsd_lr(18_309, 18_310, 12_817, 6e-4, 62), 0.0, abs_tol=1e-15)

print("GITHUB MAIN BASELINE SCHEDULE TESTS PASSED")
print("PR#360: 10,240 -> 14,336 -> full (full begins at 70% decay boundary)")
print("LR: 62-step linear warmup -> stable -> linear decay to zero")
