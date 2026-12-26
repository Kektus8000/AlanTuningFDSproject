#!/usr/bin/env bash
set -euo pipefail
cd /root/miniple/code/miniple-challenge-unified

PY=.venv-fast/bin/python
if [[ ! -x "$PY" ]]; then
  echo "Missing Python environment: $PY" >&2
  exit 1
fi
if pgrep -af '[p]ython.*train.py' >/dev/null; then
  echo "A training process is already running. Stop it before launching another." >&2
  pgrep -af '[p]ython.*train.py' || true
  exit 1
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="runs/deep_narrow_160m_experiment7_cosine_zero_${STAMP}"
mkdir -p "$OUT_DIR" runs
printf '%s\n' "$OUT_DIR" > runs/LAST_EXPERIMENT7_RUN

nohup env -u CUDA_LAUNCH_BLOCKING -u TORCH_SHOW_CPP_STACKTRACES \
  "$PY" -u train.py \
    --data-dir /root/miniple/data \
    --out-dir "$OUT_DIR" \
    --micro-batch 20 \
    --grad-accum 4 \
    --seq-len 2048 \
    --attn flash \
    --loss-backend liger \
    --compile \
    --compile-mode max-autotune-no-cudagraphs \
    --sampled-softmax pr360 \
    --min-lr-ratio 0.0 \
    --full-softmax-at-decay \
  > "$OUT_DIR/nohup.log" 2>&1 &
PID=$!
printf '%s\n' "$PID" > "$OUT_DIR/train.pid"
printf 'Started Experiment 7 (160M deep-narrow, cosine-to-zero, enlarged sampled softmax).\nPID: %s\nRun directory: %s\nLog: %s/nohup.log\n' "$PID" "$OUT_DIR" "$OUT_DIR"
