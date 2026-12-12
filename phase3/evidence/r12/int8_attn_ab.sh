#!/bin/zsh
# R12a: DiT int8-QK attention A/B (fp16 control vs int8-fp16), both MMH3_VAE_BATCH=12.
# Hypothesis from R06 bench: int8 Q/K scores on matrix units = ~-5% step time, quality structurally identical.
set -e
BIN=~/AI/h3-phase3/mm3-target/release/mmh3
MODELS=~/AI/h3-phase3/agent-b/mmh3-src/models
EVD=~/AI/h3-phase3/phase3/evidence/r12
mkdir -p $EVD
COMMON="--models $MODELS --prompt-file $HOME/AI/h3-phase3/agent-b/logs/std_prompt.txt --width 1344 --height 768 --frames 124 --steps 4 --schedule anyflow2 --attention sol --sparse-start 0 --sparse-tau 1.6 --patch anyflow2_4head_bank.safetensors --lora anyflow2_h3_t2va_33b_4step_mmh3.safetensors --seed 42124"
export MMH3_VAE_BATCH=12

# control: fp16 attention (current production default)
MMH3_VAE_BATCH=12 $BIN generate ${=COMMON} --attention-precision fp16 --out $EVD/c_fp16.mp4 > $EVD/c_fp16.log 2>&1
echo CTRL_DONE

# test: int8 QK scores (DiT only; TE/VAE stay fp16)
MMH3_VAE_BATCH=12 $BIN generate ${=COMMON} --attention-precision int8-fp16 --out $EVD/c_int8.mp4 > $EVD/c_int8.log 2>&1
echo TEST_DONE
grep -E 'steps|step time|decoded and submitted' $EVD/c_fp16.log | tail -8
grep -E 'steps|step time|decoded and submitted' $EVD/c_int8.log | tail -8