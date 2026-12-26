MiniPLE Experiment 7 — 160M Deep-Narrow, Cosine-to-Zero + Enlarged Sampled Softmax
=================================================================================

PURPOSE
-------
Test whether the strong early performance seen with cosine scheduling was partly
caused by the previous run ending above zero learning rate. Keep the 160M
architecture fixed, make cosine decay reach exactly zero on the final scheduled
optimizer step, and use larger sampled-softmax candidate sets for more of the run.

MODEL — SAME AS EXPERIMENT 3
----------------------------
- 24 layers; d_model=576; d_ff=2432
- 9 query heads / 3 KV heads; head_dim=64
- PLE dim=64; vocab=32,768; max sequence length=2,048
- GLL attention pattern repeated 8 times; local window=256
- Dense model; no MoE, experts, router, or residual scaling
- Exact parameter count expected: 160,381,272
- model.py is copied byte-for-byte from Experiment 3.

LEARNING RATE
-------------
- 10,000,000-token linear warmup (62 optimizer steps at 163,840 tokens/update)
- Cosine decay over the remainder of the full 3B-token training run
- min_lr_ratio=0.0; the cosine factor is exactly zero at step total_steps - 1
- The trainer explicitly logs the final optimizer step, so the final LR=0 is visible in metrics.jsonl and nohup.log.
- Peak LR and Muon LR remain at the existing values: 6e-4 and 8e-4

SAMPLED SOFTMAX
---------------
- The repository's three candidate-count stages are retained: 10,240, 14,336,
  and 24,576 at approximately 0%, 57%, and 81% of training, followed by full
  vocabulary at 93% (unless full-softmax-at-decay truncates the schedule sooner).
- Experiment 7 changes only the first requested width: 10,240 -> 14,336.
  The requested widths are therefore 14,336, 14,336, and 24,576 at the original
  stage boundaries. The 14,336 stage is intentionally repeated; no jump to
  24,576 is introduced at 57%.
- The launcher enables --full-softmax-at-decay. The trainer derives this point
  from stage1_steps in the prepared-data metadata, rather than assuming it is
  exactly 70.0%.
- With the expected data-decay boundary before the 81% PR #360 transition,
  the requested runtime schedule is P=14,336 from step 0 until data decay,
  then exact full-vocabulary softmax for the rest of training.
- CandidateBuilder still has 24,576 as an automatic overflow width: if one
  microbatch contains more than 14,336 distinct target IDs, it promotes that
  microbatch to 24,576 (or to full vocabulary if even that is insufficient).
- Validation always uses full-vocabulary cross entropy.

Relative to Experiment 3, only the first planned sampled-softmax width is
raised from 10,240 to 14,336. The later PR #360 thresholds and widths are
preserved; the enabled full-softmax-at-decay option can end the sampled phase
before the 81% and 93% thresholds are reached.

WHAT CHANGES / WHAT DOES NOT
----------------------------
Changes relative to Experiment 3:
1. LR schedule: cosine instead of warmup/stable/linear cooldown; final ratio 0.
2. Sampled-softmax progression: 14,336 -> 24,576 -> full at the data-decay boundary.

Everything else should stay fixed: model, tokenizer, data, data mix, batch,
grad accumulation, sequence length, optimizer settings, precision, attention
backend, loss backend, compile flags, and total token budget.

INSTALL ON VAST.AI
------------------
From the project directory:
  cd /root/miniple/code/miniple-challenge-unified
  cp model.py model.py.pre_experiment7
  cp train.py train.py.pre_experiment7
  cp sampled_softmax.py sampled_softmax.py.pre_experiment7

Extract this bundle under /root/miniple/, then copy:
  cp /root/miniple/miniple_experiment7_cosine_zero_160m/{model.py,train.py,sampled_softmax.py,count_parameters.py} .
  cp /root/miniple/miniple_experiment7_cosine_zero_160m/launch_experiment7.sh .
  cp /root/miniple/miniple_experiment7_cosine_zero_160m/test_experiment7_schedule.py .

Verify before launch:
  .venv-fast/bin/python -m py_compile model.py train.py sampled_softmax.py count_parameters.py
  .venv-fast/bin/python count_parameters.py
  .venv-fast/bin/python test_experiment7_schedule.py

Start a fresh run:
  bash launch_experiment7.sh

The launcher passes --full-softmax-at-decay. Do not remove this flag if you
want exact full softmax to begin at the prepared data-decay boundary.

IMPORTANT
---------
- This is a new ablation. Do not resume a checkpoint from Experiments 1-6.
- The trainer uses a unique schedule marker and rejects checkpoints with a
  different LR schedule.
- This version intentionally uses --full-softmax-at-decay. The requested
  schedule is 14,336 candidates until the data-decay boundary, then full
  softmax. CandidateBuilder may promote individual microbatches to 24,576 if
  they contain more than 14,336 distinct target IDs.
- The final scheduled optimizer step is assigned LR=0 by design. That means
  the last batch is processed but its optimizer update has zero magnitude.
  This endpoint convention makes the logged LR schedule visibly reach zero.

DEPENDENCIES
------------
The project environment must retain its existing attention_sinks.py, muon.py,
data_progress.py, validation_reference.py and other runtime support modules. This bundle provides
model.py, trainer, sampled-softmax candidate builder, launcher, parameter check,
and schedule test; it does not include training data or the Python environment.
