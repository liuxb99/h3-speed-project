#!/bin/bash
# R04: validate the alloc-flush fix. Pool-hit path no longer drains the queue.
set -u
cd ~/AI/h3-phase3/agent-b/mmh3-src || exit 1
EV=~/AI/h3-phase3/phase3/evidence/r04
mkdir -p "$EV"
cp ~/AI/h3-phase3/phase3/evidence/r02/prompt.txt "$EV/prompt.txt"
BIN=~/AI/h3-phase3/mm3-target/release/mmh3

run() {
  local label="$1"; shift
  local out="$1"; shift
  {
    echo "=== $label start $(date '+%F %T') ==="
    sysctl vm.swapusage | sed 's/^/swap: /'
    curl -s -m 5 http://127.0.0.1:8080/health | head -c 120; echo " <- strata pre"
  } > "$EV/$label.log"
  local t0=$(date +%s)
  env "$@" "$BIN" generate \
    --prompt-file "$EV/prompt.txt" --seed 42124 \
    --width 1344 --height 768 --frames 124 --steps 4 \
    --schedule anyflow2 --attention sol --sparse-start 0 \
    --patch anyflow2_4head_bank.safetensors \
    --lora anyflow2_h3_t2va_33b_4step_mmh3.safetensors \
    --models models --out "$out" >> "$EV/$label.log" 2>&1
  local exit=$?
  local t1=$(date +%s)
  {
    echo "EXIT=$exit E2E_WALL_S=$((t1-t0))"
    sysctl vm.swapusage | sed 's/^/swap: /'
    curl -s -m 5 http://127.0.0.1:8080/health | head -c 120; echo " <- strata post"
  } >> "$EV/$label.log"
  echo "${label}_DONE exit=$exit e2e=$((t1-t0))"
}

P=MMH3_DIT_PROFILE=1
run runG_fix_prof    "$EV/runG_fix_prof.mp4"    PATH="$PATH" $P
run runH_fix_leaving4 "$EV/runH_fix_leaving4.mp4" PATH="$PATH" $P MMH3_ALLOC_LEAVING=4
run runI_fix_noprof  "$EV/runI_fix_noprof.mp4"  PATH="$PATH" PATH="$PATH"
echo R04_MATRIX_DONE