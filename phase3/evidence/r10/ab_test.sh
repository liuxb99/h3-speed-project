#!/bin/zsh
# R10c A/B: bucketed pool (default ON) vs exact-match (MMH3_POOL_BUCKET=0)
# leader-local, tau=1.6, seed 42124, canonical QUALITY config, profile stats on.
set -u
EVD=~/AI/h3-phase3/phase3/evidence/r10
MMH3=~/AI/h3-phase3/mm3-target/release/mmh3
MODELS=~/AI/h3-phase3/agent-b/mmh3-src/models
cd ~/AI/h3-phase3/agent-b/mmh3-src

run() {
  local tag=$1 bucket=$2
  local log=$EVD/ab_bucket$tag.log
  MMH3_DIT_PROFILE=1 MMH3_POOL_BUCKET=$bucket \
  $MMH3 generate \
    --models $MODELS \
    --prompt-file ~/AI/h3-phase3/agent-b/logs/std_prompt.txt \
    --width 1344 --height 768 --frames 124 \
    --steps 4 --schedule anyflow2 \
    --attention sol --sparse-start 0 --sparse-tau 1.6 \
    --patch anyflow2_4head_bank.safetensors \
    --lora anyflow2_h3_t2va_33b_4step_mmh3.safetensors \
    --seed 42124 \
    --out $EVD/ab_bucket$tag.mp4 > $log 2>&1
  echo "AB$tag-DONE rc=$?"
}

run A 0   # exact-match pool (pre-R10 behavior)
run B 1   # bucketed pool (R10)
echo R10C-AB-DONE