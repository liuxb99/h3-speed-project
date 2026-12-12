#!/bin/zsh
# R15: current-code step budget via DIT_SYNC (post-R07 fused GEMM, post-R11/R12).
# Goal: attribute the ~15% non-GEMM remainder per step (norms/rope/adaln/quant/dispatch)
# and find any component >1s/step worth fusing. FOX seed 42124, tau=1.6, canonical.
set -e
BIN=~/AI/h3-phase3/mm3-target/release/mmh3
MODELS=~/AI/h3-phase3/agent-b/mmh3-src/models
EVD=~/AI/h3-phase3/phase3/evidence/r15
mkdir -p $EVD
MMH3_DIT_PROFILE=1 MMH3_DIT_SYNC=1 $BIN generate \
  --models $MODELS \
  --prompt-file $HOME/AI/h3-phase3/agent-b/logs/std_prompt.txt \
  --width 1344 --height 768 --frames 124 --steps 4 \
  --schedule anyflow2 --attention sol --sparse-start 0 --sparse-tau 1.6 \
  --patch anyflow2_4head_bank.safetensors \
  --lora anyflow2_h3_t2va_33b_4step_mmh3.safetensors \
  --seed 42124 \
  --out $EVD/r15_sync.mp4 > $EVD/r15_sync.log 2>&1
echo "exit=$?"
grep -E 'DIT-SYNC|DIT-PHASES|step [0-9]/4|decoded' $EVD/r15_sync.log | cut -c1-160 | head -20