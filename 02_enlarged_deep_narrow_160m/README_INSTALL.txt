MiniPLE dense deep-narrow ~160.4M parameter architecture
========================================================

Source of truth
---------------
This is based on the latest uploaded dense source bundle:
miniple_final_model_train_updated.zip (architecture v3, 24 layers x 576 width,
FFN 1920, GLL attention pattern, PLE dim 64, vocab 32768, 146,225,496 params).
The v4 change widens only the per-layer dense FFN from 1920 to 2432.

New architecture
----------------
- 24 Transformer layers (unchanged)
- d_model=576 (unchanged)
- d_ff=2432 (was 1920)
- 9 query heads / 3 KV heads, head_dim=64 (unchanged)
- attention pattern GLL repeated 8 times (unchanged)
- PLE dim=64, vocabulary=32768 (unchanged)
- No experts / no routing / no MoE

Exact parameter budget
----------------------
Old architecture (d_ff=1920): 146,225,496 parameters
New architecture (d_ff=2432): 160,381,272 parameters
Project band: 131,846,415 to 161,145,617
Headroom under maximum: 764,345 parameters
Increase over old dense model: 14,155,776 (+9.68%)

The training script performs a hard parameter-band check after reading the
actual dataset vocabulary and instantiating the model. If the vocabulary or
configuration changes the count beyond the allowed band, training exits before
optimizer creation.

Installation
------------
On Vast.ai, from the project directory, back up the old dense model and trainer,
then copy these two files into the project. Keep the existing support modules
(sampled_softmax.py, muon.py, data_progress.py, validation_reference.py,
attention_sinks.py) and the prepared data unchanged.

    cd /root/miniple/code/miniple-challenge-unified
    cp model.py model.py.pre_160m
    cp train.py train.py.pre_160m

Extract the bundle into /root/miniple/ and copy:

    cp /root/miniple/miniple_deep_narrow_160m/{model.py,train.py,count_parameters.py,launch_deep_narrow_160m.sh} .

Verify count and syntax:

    .venv-fast/bin/python -m py_compile model.py train.py count_parameters.py
    .venv-fast/bin/python count_parameters.py

Then launch a fresh dense run:

    bash launch_deep_narrow_160m.sh

Log:

    RUN_DIR="$(cat runs/LAST_DENSE_RUN)"
    tail -f "$RUN_DIR/nohup.log"

Checkpoint compatibility
------------------------
The model architecture version is bumped from 3 to 4. This intentionally rejects
old 146.2M dense checkpoints and every Shared-MoE checkpoint. The widened FFN
has different tensor shapes, so start a fresh training run; do not resume v3 or
MoE checkpoints.

Training settings in the provided launcher
-------------------------------------------
- micro-batch 20, gradient accumulation 4, sequence length 2048
- effective tokens/update: 163,840
- FlashAttention backend required
- Liger fused loss required
- torch.compile enabled with max-autotune-no-cudagraphs
- gradient checkpointing not enabled by default (dense baseline behavior)

The launcher refuses to start when it detects another python train.py process.
