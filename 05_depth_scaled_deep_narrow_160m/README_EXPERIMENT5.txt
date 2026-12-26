MiniPLE Experiment 5 — 160M Deep-Narrow with Depth-Dependent Residual Scaling

PURPOSE
Test the proposed parameter-free depth schedule on the same 24x576 / FFN=2432
MiniPLE used in Experiments 2/3:

    residual_scale(layer_idx) = 1 / sqrt(layer_idx + 1)

The same scalar is applied to all three residual branches in every block:
    x = x + scale * attention(x)
    x = x + scale * mlp(x)
    x = x + scale * ple(x, ple)

Layer indices are zero-based. The first block has scale 1.0; the final (24th)
block has scale 1/sqrt(24) ~= 0.204124. The scale is a fixed Python scalar,
not a Parameter or buffer. It adds zero learned parameters. Parameter count
remains exactly 160,381,272 for vocabulary size 32,768.

SCIENTIFIC CAVEAT
This exact progressive schedule is a hypothesis/ablation, not a direct
reproduction of the principal paper recipe. Depth-muP uses a constant a/sqrt(L)
multiplier for each residual block and also prescribes depth-dependent learning
rate scaling; this implementation only applies the proposed layer-index rule
and does not change MuonAdamW learning rates. The Depth-muP paper's strongest
analysis is for one-layer residual blocks and discusses limitations for
multi-sublayer Transformers. This MiniPLE block has attention, MLP and PLE
branches, so use validation to determine whether it helps.

Relevant research:
- Bordelon et al., "Depthwise Hyperparameter Transfer in Residual Networks:
  Dynamics and Scaling Limit", ICLR 2024:
  https://proceedings.iclr.cc/paper_files/paper/2024/hash/5f5f7b6080dcadced61cf5d96f7c6dde-Abstract-Conference.html
- Yang et al., "Feature Learning in Infinite-Depth Neural Networks":
  https://openreview.net/pdf?id=xxYfmRTwyX
- Liu et al., "BranchNorm: Robustly Scaling Extremely Deep Transformers",
  Findings of ACL 2024: https://aclanthology.org/2024.findings-acl.695/

MODEL
- architecture_version=5 (fresh run; old v4 checkpoints intentionally rejected)
- 24 layers, d_model=576, d_ff=2432
- 9 query heads, 3 KV heads, head_dim=64
- attention pattern GLL repeated 8 times
- PLE dimension 64
- vocab=32,768
- trainable params: 160,381,272
- no MoE and no other architectural changes

TRAINING RECIPE
The trainer is based on Experiment 3's repository-baseline trainer, unchanged
except for printing/logging the new model-config scaling details:
- PR#360 sampled softmax helper
- linear 10M-token warmup, stable to stage-1 boundary, then linear LR decay to 0
- same MuonAdamW settings, data mixture, token budgets, validation and checkpointing
- default launcher: microbatch 20, grad accumulation 4, seq_len 2048
- FlashAttention, Liger, torch.compile mode max-autotune-no-cudagraphs
- no gradient checkpointing, matching Experiment 3 by default

FILES
- model.py: v5 residual-scaling model
- train.py: Experiment-3 GitHub-baseline trainer with scale metadata printed
- sampled_softmax.py: PR#360 candidate builder/helper
- launch_depth_scaled_experiment5.sh: separate output dir and pointer
- count_parameters.py: exact parameter budget check
- smoke_test_depth_scaled.py: small forward/backward and no-extra-parameter test
- test_repo_baseline_schedule.py: baseline schedule test

INSTALL
From project root /root/miniple/code/miniple-challenge-unified, upload the zip
to /root/miniple and run:

  cp model.py model.py.pre_experiment5
  cp train.py train.py.pre_experiment5
  cp sampled_softmax.py sampled_softmax.py.pre_experiment5
  unzip -o /root/miniple/miniple_deep_narrow_depth_scaled_160m_exp5_bundle.zip -d /root/miniple
  cp /root/miniple/miniple_deep_narrow_depth_scaled_160m/{model.py,train.py,sampled_softmax.py,count_parameters.py,smoke_test_depth_scaled.py,test_repo_baseline_schedule.py,launch_depth_scaled_experiment5.sh} .

  .venv-fast/bin/python -m py_compile model.py train.py sampled_softmax.py
  .venv-fast/bin/python test_repo_baseline_schedule.py
  .venv-fast/bin/python smoke_test_depth_scaled.py
  .venv-fast/bin/python count_parameters.py

Then start a fresh run:
  bash launch_depth_scaled_experiment5.sh

The launch script refuses to start while a train.py process is active. It
writes runs/LAST_DENSE_DEPTH_SCALED_RUN and a separate output directory.
Do not resume an unscaled experiment checkpoint: architecture v5 intentionally
rejects architecture v4 checkpoints even though tensor shapes match.
