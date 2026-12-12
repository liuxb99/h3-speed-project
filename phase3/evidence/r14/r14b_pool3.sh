#!/bin/zsh
# R14b: discriminate the server-vs-CLI VAE delta (+2.7s).
# R14 killed the IPC hypothesis (leader-local decode = 25.1-26.1s, same as chunked).
# Next suspect: MMH3_POOL_LIMIT_GB=3 is process-wide — it also caps the leader's VAE
# buffer pool, while every CLI 22.4s measurement ran with the default 8GB pool.
# This run: CLI leader path (identical flags to R12 A/B), POOL_LIMIT_GB=3 added.
# If VAE wall ~25s -> pool limit is the cause; if ~22.4s -> process-level/env factor.
set -e
BIN=~/AI/h3-phase3/mm3-target/release/mmh3
MODELS=~/AI/h3-phase3/agent-b/mmh3-src/models
EVD=~/AI/h3-phase3/phase3/evidence/r14
MMH3_POOL_LIMIT_GB=3 MMH3_VAE_BATCH=12 $BIN generate \
  --models $MODELS \
  --prompt-file $HOME/AI/h3-phase3/agent-b/logs/std_prompt.txt \
  --width 1344 --height 768 --frames 124 --steps 4 \
  --schedule anyflow2 --attention sol --sparse-start 0 --sparse-tau 1.6 \
  --patch anyflow2_4head_bank.safetensors \
  --lora anyflow2_h3_t2va_33b_4step_mmh3.safetensors \
  --seed 42124 \
  --out $EVD/r14b_pool3.mp4 > $EVD/r14b_pool3.log 2>&1
echo "exit=$?"
grep -E 'step [0-9]/4|decoded|total' $EVD/r14b_pool3.log | cut -c1-110