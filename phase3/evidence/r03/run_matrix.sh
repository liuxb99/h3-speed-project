#!/bin/bash
# R03: pipeline-depth knobs. Does a deeper in-flight queue / bigger batch close the 15s/step GPU starvation?
set -u
cd ~/AI/h3-phase3/agent-b/mmh3-src || exit 1
EV=~/AI/h3-phase3/phase3/evidence/r03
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
run runD_default      "$EV/runD_default.mp4"      PATH="$PATH" $P
run runE_if6_b256     "$EV/runE_if6_b256.mp4"     PATH="$PATH" $P MMH3_INFLIGHT=6 MMH3_BATCH_OPS=256
run runF_if12_b512    "$EV/runF_if12_b512.mp4"    PATH="$PATH" $P MMH3_INFLIGHT=12 MMH3_BATCH_OPS=512
echo R03_MATRIX_DONE