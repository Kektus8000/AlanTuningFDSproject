MiniPLE 160M dense architecture — Experiment 3: GitHub-main training baseline

SOURCE BASIS
The training recipe has been aligned to the current main branch of:
https://github.com/spindro/miniple-challenge

MODEL — UNCHANGED
- model.py is byte-for-byte the v4 dense 160M architecture from the prior bundle.
- 24 layers, d_model=576, d_ff=2432, 9 Q heads / 3 KV heads, PLE=64, vocab=32768.
- Exact trainable parameter count: 160,381,272 (inside 131,846,415–161,145,617).
- No MoE, experts, router, or model-side changes.

TRAINING RECIPE RESTORED TO CURRENT GITHUB MAIN
1. Sampled softmax:
   - Default mode: PR #360 shared-negative sampled softmax.
   - Candidate sizes/fractions from the repo's sampled_softmax.py:
       P=10,240 for 0–57%
       P=14,336 for 57–81%
       P=24,576 for 81–93%
       exact full vocabulary after 93%
   - train.py defaults to --full-softmax-at-decay, which ends sampling at the
     stage-1/decay boundary if earlier than 93%.
   - With the supplied data recipe (stage1=2.1B, decay=0.9B; ~70/30), the
     actual schedule is P=10,240 for 0–57%, P=14,336 for 57–70%, then exact
     full-vocabulary softmax for 70–100%. The 24,576 phase is bypassed because
     full softmax begins at decay. This is how current main combines PR#360
     with --full-softmax-at-decay.
   - Validation always uses full-vocabulary cross entropy.
2. Learning rate:
   - 10M predicted-token linear warmup.
   - Stable peak LR until the end of stage 1 (default prepared data boundary 2.1B).
   - Linear decay to zero across the final decay stage (default 0.9B).
   - No cosine schedule, no square-root cooldown, no min_lr_ratio.
3. Optimizer and remaining training machinery are retained from the existing
   dense 160M trainer: MuonAdamW, lr=6e-4, muon_lr=8e-4, betas 0.9/0.95,
   weight decay 0.1, grad clip 1.0, data/curriculum, loader, eval, logging,
   checkpointing and compile support.

IMPORTANT CLARIFICATION
The current GitHub main default is NOT full-vocabulary softmax on every training
step. It defaults to PR#360 sampled softmax and switches to full softmax at decay.
Use --sampled-softmax off only if you deliberately want an all-full-softmax run;
that is an additional ablation and is not the current main-branch default.

FILES
- train.py: updated training script for this ablation.
- model.py: included as a byte-identical copy of the user's 160M dense model.
  Do not overwrite model.py unless you want to restore this exact copy.
- sampled_softmax.py: helper module used by the trainer and schedule test. The
  important PR#360 defaults match the current main branch. Your existing file
  should report the same values; replace it only if it does not.
- test_repo_baseline_schedule.py: tests the exact effective candidate and LR
  transitions for the 3B / 163,840-token-update recipe.
- count_parameters.py: checks model version and parameter budget.
- launch_experiment3_repo_baseline.sh: optional launcher with a separate run
  directory and LAST_DENSE_BASELINE_RUN pointer.

INSTALL
From the project directory on Vast.ai:
  cp train.py train.py.pre_experiment3
  cp /root/miniple/miniple_dense_160m_github_baseline/train.py .

Then verify the sampled-softmax helper is from current main:
  grep -nE 'PR360_CANDIDATE_COUNTS|PR360_FRACTIONS' sampled_softmax.py
Expected:
  PR360_CANDIDATE_COUNTS = (10_240, 14_336, 24_576)
  PR360_FRACTIONS = (0.57, 0.81, 0.93)
If not, replace it with the bundled sampled_softmax.py.

Tests:
  .venv-fast/bin/python -m py_compile train.py model.py sampled_softmax.py
  .venv-fast/bin/python test_repo_baseline_schedule.py
  .venv-fast/bin/python count_parameters.py

Start a fresh run. Do not resume a checkpoint made with the previous custom
cosine LR schedule / custom candidate schedule: the trainer rejects a differing
LR-schedule marker, and this is intended as a separate ablation.

Optional separate launcher:
  bash launch_experiment3_repo_baseline.sh
It keeps micro_batch=20, grad_accum=4, seq_len=2048, FlashAttention, Liger,
compile mode max-autotune-no-cudagraphs, and starts a fresh named output folder.
