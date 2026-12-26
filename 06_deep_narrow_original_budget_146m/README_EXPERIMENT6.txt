MiniPLE Experiment 6 — 146.2M Deep-Narrow, GitHub-Main Training Recipe

PURPOSE
Compare the original-budget deep-narrow model against Experiment 3's enlarged
160.4M deep-narrow model, while holding the training recipe and architecture
family fixed. This isolates the effect of increasing FFN capacity/parameter
count within the same 24-layer, 576-wide design.

MODEL
- architecture_version=6 (fresh run; incompatible checkpoints are rejected)
- layers=24, d_model=576, d_ff=1920
- query heads=9, KV heads=3, head_dim=64
- attention pattern="GLL" repeated 8 times
- PLE dimension=64
- vocabulary=32,768
- trainable parameters=146,225,496
- No MoE, no depth scaling, no learned parameter additions

CONTROLLED COMPARISON
Experiment 3: same architecture family, FFN=2432, 160,381,272 parameters.
Experiment 6: FFN=1920, 146,225,496 parameters.
Only the FFN width/parameter budget changes. Both use the same GitHub-main
PR#360 candidate helper and warmup -> stable -> linear LR decay recipe.

TRAINING RECIPE (MATCHES EXPERIMENT 3)
- PR#360 candidates: 10,240 -> 14,336 -> 24,576, with full softmax at stage-1
  decay boundary. For the configured 70% stage boundary, this resolves to
  10,240 for 0-57%, 14,336 for 57-70%, full softmax from 70% onward.
- 10M-token linear warmup; stable through stage 1; linear cooldown to zero.
- MuonAdamW, data mixture, token budgets, validation and checkpoint logic match Exp 3.
- Default launch: micro-batch 20, grad_accum 4, seq_len 2048.
- FlashAttention, Liger and torch.compile max-autotune-no-cudagraphs enabled.
- Same shared project data/support modules required by Experiments 1-5.

INSTALL
From /root/miniple/code/miniple-challenge-unified, after uploading the ZIP to
/root/miniple:

  cp model.py model.py.pre_experiment6
  cp train.py train.py.pre_experiment6
  cp sampled_softmax.py sampled_softmax.py.pre_experiment6
  unzip -o /root/miniple/miniple_deep_narrow_original_budget_146m_exp6_bundle.zip -d /root/miniple
  cp /root/miniple/miniple_deep_narrow_original_budget_146m_exp6/{model.py,train.py,sampled_softmax.py,count_parameters.py,test_exp6_architecture.py,test_repo_baseline_schedule.py,launch_experiment6_original_budget.sh} .

  .venv-fast/bin/python -m py_compile model.py train.py sampled_softmax.py count_parameters.py
  .venv-fast/bin/python test_exp6_architecture.py
  .venv-fast/bin/python test_repo_baseline_schedule.py
  .venv-fast/bin/python count_parameters.py

START
  bash launch_experiment6_original_budget.sh

The launcher writes runs/LAST_DENSE_EXP6_RUN and refuses to start if a train.py
process is already active. Start from fresh initialization; do not resume
Experiment 3 (architecture_version 4) or any earlier/MoE checkpoint.
