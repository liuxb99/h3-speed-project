#!/bin/zsh
# R11b: VAE tile-batching A/B. p1 (batch=1) already exists as baseline.
set -u
EVD=~/AI/h3-phase3/phase3/evidence/r11
MMH3=~/AI/h3-phase3/mm3-target/release/mmh3
MODELS=~/AI/h3-phase3/agent-b/mmh3-src/models
cd ~/AI/h3-phase3/agent-b/mmh3-src

gen() {
  local tag=$1; local batch=$2
  MMH3_VAE_BATCH=$batch \
  $MMH3 generate \
    --models $MODELS \
    --prompt-file ~/AI/h3-phase3/agent-b/logs/std_prompt.txt \
    --width 1344 --height 768 --frames 124 \
    --steps 4 --schedule anyflow2 \
    --attention sol --sparse-start 0 --sparse-tau 1.6 \
    --patch anyflow2_4head_bank.safetensors \
    --lora anyflow2_h3_t2va_33b_4step_mmh3.safetensors \
    --seed 42124 \
    --out $EVD/vae_$tag.mp4 > $EVD/vae_$tag.log 2>&1
  echo "R11-$tag-DONE rc=$? batch=$batch"
  grep 'decoded and submitted' $EVD/vae_$tag.log | tail -1
}

gen b6 6
gen b12 12
echo R11B-ALL-DONE