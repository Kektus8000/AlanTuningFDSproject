#!/usr/bin/env python3
"""Check Experiment 7's LR endpoint and source-faithful sampled-softmax schedule."""
from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = HERE / "train.py"
sys.path.insert(0, str(HERE))
from sampled_softmax import CandidateBuilder  # noqa: E402

tree = ast.parse(TRAIN.read_text())
selected = []
for node in tree.body:
    if isinstance(node, ast.Assign):
        names = {target.id for target in node.targets if isinstance(target, ast.Name)}
        if names & {"PR360_CANDIDATE_COUNTS", "PR360_FRACTIONS"}:
            selected.append(node)
    elif isinstance(node, ast.FunctionDef) and node.name in {
        "pr360_candidate_count", "schedule_transitions", "cosine_lr_factor"
    }:
        selected.append(node)

ns = {"math": math}
exec(compile(ast.Module(body=selected, type_ignores=[]), str(TRAIN), "exec"), ns)
counts = ns["PR360_CANDIDATE_COUNTS"]
fractions = ns["PR360_FRACTIONS"]
pr360_candidate_count = ns["pr360_candidate_count"]
schedule_transitions = ns["schedule_transitions"]
cosine_lr_factor = ns["cosine_lr_factor"]

# Only the original first count changes. The duplicate width deliberately
# preserves the 57% transition without increasing P at that point.
assert counts == (14_336, 14_336, 24_576), counts
assert fractions == (0.57, 0.81, 0.93), fractions

# Approximate 3B-token run: 163,840 tokens/update gives ~18,310 steps.
total_steps = 18_310
warmup_steps = 62
stage1_steps = math.ceil(total_steps * 0.70)

# With full-softmax-at-decay enabled before the 81% transition, the actual
# requested schedule is 14,336 from step 0 to data decay, then full softmax.
transitions_decay = schedule_transitions(
    total_steps, 32_768, full_start_step=stage1_steps
)
expected_decay = [(0, 14_336), (stage1_steps, 0)]
assert transitions_decay == expected_decay, (transitions_decay, expected_decay)
assert pr360_candidate_count(0, total_steps, 32_768, full_start_step=stage1_steps) == 14_336
assert pr360_candidate_count(math.ceil(total_steps * 0.57), total_steps, 32_768,
                             full_start_step=stage1_steps) == 14_336
assert pr360_candidate_count(stage1_steps, total_steps, 32_768,
                             full_start_step=stage1_steps) == 0

# Without the decay override, the original 81% and 93% stages remain intact.
transitions_native = schedule_transitions(total_steps, 32_768)
expected_native = [
    (0, 14_336),
    (math.ceil(total_steps * 0.81), 24_576),
    (math.ceil(total_steps * 0.93), 0),
]
assert transitions_native == expected_native, (transitions_native, expected_native)

# CandidateBuilder preserves all target IDs and escalates only when needed.
builder = CandidateBuilder(32_768, candidate_counts=(14_336, 24_576))
assert builder._resolve_count(14_336, 10_000) == 14_336
assert builder._resolve_count(14_336, 15_000) == 24_576
assert builder._resolve_count(14_336, 25_000) == 32_768
small_targets = list(range(64))
candidates, target_positions, actual_p = builder.build(14_336, small_targets)
assert actual_p == 14_336
assert candidates is not None and len(candidates) == 14_336
assert target_positions is not None and len(target_positions) == len(small_targets)
assert all(candidates[pos] == target for pos, target in zip(target_positions, small_targets))

# Warmup reaches peak; post-warmup cosine is monotonic and reaches exactly zero
# on the final scheduled optimizer step when min_lr_ratio=0.
factors = [cosine_lr_factor(s, total_steps, warmup_steps, 0.0)
           for s in range(total_steps)]
assert math.isclose(factors[0], 1.0 / warmup_steps, rel_tol=1e-12)
assert math.isclose(factors[warmup_steps - 1], 1.0, rel_tol=1e-12)
assert math.isclose(factors[warmup_steps], 1.0, rel_tol=1e-12)
assert all(a >= b for a, b in zip(factors[warmup_steps:], factors[warmup_steps + 1:]))
assert math.isclose(factors[-1], 0.0, abs_tol=1e-15)

print("EXPERIMENT 7 SCHEDULE TESTS PASSED")
print("LR: linear warmup -> full-run cosine -> exactly 0 at final scheduled step")
print("Sampled softmax: requested P=14,336 until data decay -> full vocabulary")
print("PR #360 later stages preserved; per-microbatch fallback to P=24,576 remains enabled")
