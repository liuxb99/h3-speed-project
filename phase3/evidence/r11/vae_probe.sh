#!/bin/zsh
# R11: VAE phase profiling — where do the 28.8s go?
# P1 = async enqueue view (MMH3_VAE_PROFILE), P2 = honest per-phase attribution (+SYNC).
set -u
EVD=~/AI/h3-phase3/phase3/evidence/r11
mkdir -p $EVD
MMH3=~/AI/h3-phase3/mm3-target/release/mmh3
MODELS=~/AI/h3-phase3/agent-b/mmh3-src/models
cd ~/AI/h3-phase3/agent-b/mmh3-src

gen() {
  local tag=$1; shift
  env "$@" \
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
  echo "R11-$tag-DONE rc=$?"
}

gen p1 MMH3_VAE_PROFILE=1
gen p2 MMH3_VAE_PROFILE=1 MMH3_VAE_SYNC=1
echo R11-PROBE-ALL-DONE