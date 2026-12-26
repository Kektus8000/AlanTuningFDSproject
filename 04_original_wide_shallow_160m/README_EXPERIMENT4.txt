MiniPLE Experiment 4 — Original GitHub wide/shallow architecture at a matched ~160M parameter budget

PURPOSE
Compare the depth/width allocation while holding the total parameter count and Experiment 3 training recipe approximately constant. Experiment 3 is deep/narrow; Experiment 4 restores the original GitHub wide/shallow geometry.

SOURCE BASIS
Public repository and current main model.py:
https://github.com/spindro/miniple-challenge
https://github.com/spindro/miniple-challenge/blob/main/model.py

The GitHub main MiniPLEConfig specifies:
- n_layers=18
- d_model=640
- d_ff=3072
- n_heads=8, n_kv_heads=2, head_dim=64
- attention_pattern="GGLLLGLLLGLLLGLLLG" (6 global and 12 local layers)
- local_window=256, global_nope=True, PLE dimension=64
- vocab_size=32768, max_seq_len=2048
- ReLU-squared two-matrix FFN; token embedding tied to output head

The public repository describes the original baseline as 146,496,016 parameters. The included count_parameters.py independently reproduces exactly 146,496,016 for the original architecture with d_ff=3072, before the matched-budget adjustment.

MATCHED-BUDGET CHANGE
To match Experiment 3's ~160M size without changing the original wide/shallow depth or hidden width, only d_ff is increased from 3072 to 3648. The two bias-free FFN matrices per layer add:
18 * 2 * 640 * (3648 - 3072) = 13,271,040 parameters.
Expected total is 159,767,056, within the project band 131,846,415–161,145,617.

COMPARISON ARCHITECTURES
Experiment 3 deep/narrow:
- 24 layers, d_model=576, d_ff=2432, 9 Q / 3 KV heads
- 160,381,272 parameters

Experiment 4 original wide/shallow:
- 18 layers, d_model=640, d_ff=3648, 8 Q / 2 KV heads
- 159,767,056 parameters

The difference is 614,216 parameters (0.383% relative to Experiment 3), so this is a close parameter-matched comparison.

CONTROLLED TRAINING RECIPE
The included train.py is the Experiment 3 trainer with only three edits: experiment description, default output/final-checkpoint names, and a hard check for the Experiment 4 architecture. The optimizer, data curriculum, batch geometry, seed, validation, PR#360 sampled-softmax schedule, and repository WSD learning-rate schedule are otherwise unchanged.

- PR#360 shared-negative candidate schedule from sampled_softmax.py: 10,240 -> 14,336 -> 24,576 -> full, with --full-softmax-at-decay.
- Given the prepared data's ~70% stage-1 boundary, effective schedule is 10,240 candidates through 57%, 14,336 until 70%, then exact full-vocabulary softmax.
- 10M-token linear warmup; stable peak LR through the stage-1 boundary; linear decay to zero across the final decay stage.
- MuonAdamW: lr=6e-4, muon_lr=8e-4, betas 0.9/0.95, weight decay 0.1, grad clip 1.0.
- micro-batch=20, grad_accum=4, seq_len=2048 (163,840 tokens/update).
- FlashAttention, Liger and torch.compile settings match Experiment 3.
- Data, tokenizer, validation set and data mixture unchanged.

MODEL VERSION
architecture_version=5. This run uses a distinct architecture identity. It cannot load Experiment 3's architecture_version=4 deep/narrow checkpoint or any MoE checkpoint. Start from random initialization.

FILES
- model.py: MiniPLE implementation with original GitHub wide/shallow geometry and v5 checkpoint identity.
- train.py: Experiment 3 trainer; same training logic and schedule, with an Experiment 4 architecture guard.
- sampled_softmax.py: PR#360 helper with baseline candidate sizes/fractions.
- count_parameters.py: meta-device exact parameter counter plus original GitHub count cross-check.
- test_repo_baseline_schedule.py: schedule boundary test.
- launch_experiment4_original_wide_shallow.sh: separate output folder and run pointer.

INSTALL
Upload the ZIP to /root/miniple/ and from the project directory:

  cd /root/miniple/code/miniple-challenge-unified
  cp model.py model.py.pre_experiment4
  cp train.py train.py.pre_experiment4
  cp sampled_softmax.py sampled_softmax.py.pre_experiment4
  unzip -o /root/miniple/miniple_original_wide_shallow_160m_exp4_bundle.zip -d /root/miniple
  cp /root/miniple/miniple_original_wide_shallow_160m_exp4/{model.py,train.py,sampled_softmax.py,count_parameters.py,test_repo_baseline_schedule.py,launch_experiment4_original_wide_shallow.sh} .

Keep support modules such as attention_sinks.py, muon.py, data_progress.py and validation_reference.py unchanged.

VERIFY
  .venv-fast/bin/python -m py_compile model.py train.py sampled_softmax.py count_parameters.py
  .venv-fast/bin/python count_parameters.py
  .venv-fast/bin/python test_repo_baseline_schedule.py

Expected parameter output:
- Original GitHub FFN=3072 cross-check: 146,496,016
- Experiment 4 FFN=3648: 159,767,056
- Budget check: PASS

START
Ensure no other train.py process is active. Then:
  bash launch_experiment4_original_wide_shallow.sh

The run writes runs/LAST_WIDE_SHALLOW_160M_RUN and creates a separate runs/original_wide_shallow_160m_experiment4_<timestamp>/ directory.
