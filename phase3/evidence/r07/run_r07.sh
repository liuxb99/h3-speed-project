#!/bin/bash
# R07: resident-worker warm-start test. Same seed/prompt/config as R06 runM, but the leader
# delegates to the persistent `mmh3 worker` on 127.0.0.1:7833 so no per-run model load.
set -u
cd ~/AI/h3-phase3/agent-b/mmh3-src || exit 1
EV=~/AI/h3-phase3/phase3/evidence/r07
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
  env MMH3_DIT_PROFILE=1 "$@" "$BIN" generate \
    --prompt-file "$EV/prompt.txt" --seed 42124 \
    --width 1344 --height 768 --frames 124 --steps 4 \
    --schedule anyflow2 --attention sol --sparse-start 0 \
    --attention-precision int8-fp16 \
    --patch anyflow2_4head_bank.safetensors \
    --lora anyflow2_h3_t2va_33b_4step_mmh3.safetensors \
    --models models --worker 127.0.0.1:7833 --out "$out" >> "$EV/$label.log" 2>&1
  local exit=$?
  local t1=$(date +%s)
  {
    echo "EXIT=$exit E2E_WALL_S=$((t1-t0))"
    sysctl vm.swapusage | sed 's/^/swap: /'
    curl -s -m 5 http://127.0.0.1:8080/health | head -c 120; echo " <- strata post"
  } >> "$EV/$label.log"
  echo "$label EXIT=$exit E2E=$((t1-t0))s"
}

run runW_warm1 "$EV/runW_warm1_prof.mp4"
run runW_warm2 "$EV/runW_warm2_prof.mp4"