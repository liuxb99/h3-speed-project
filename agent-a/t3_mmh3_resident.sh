#!/bin/bash
# Agent A r11: T3 full-res 1344x768x124f mmh3 resident server cold+warm test.
# Lane 2 of phase2 R01-R05. Std prompt seed 42124, FastH3 4-step rank64 patch.
set -u
AB=~/AI/h3-speed-project-20261210/agent-b
SRC=$AB/mmh3-src
BIN=$SRC/target/release/mmh3
PORT=8098
OUT=~/AI/h3-phase2/wt-a/RESULTS/a2_evidence/t3_mmh3_resident
mkdir -p "$OUT"
LOG=$OUT/t3_resident.log
LOCK=~/AI/h3-speed-project-20261210/RESULTS/gpu.lock

snap() { # $1=tag
  {
    echo "--- $1 $(date +%H:%M:%S) ---"
    curl -s -m5 http://127.0.0.1:8080/health
    echo
    sysctl -n vm.swapusage
    vm_stat | awk '/Pages free/{f=$3}/Pages inactive/{i=$3}/Pages wired down/{w=$4}/Pages occupied by compressor/{c=$5}END{printf "vm_stat free=%s inactive=%s wired=%s compressor=%s\n",f,i,w,c}'
    df -h / | tail -1
  } >> "$LOG" 2>&1
}

echo "=== T3 mmh3 resident cold+warm $(date) ===" > "$LOG"
snap strata_before

export MMH3_MODELS=$SRC/models
"$BIN" server --listen 127.0.0.1:$PORT --models "$SRC/models" > "$OUT/server_proc.log" 2>&1 &
SRV=$!
echo "server_pid=$SRV port=$PORT" >> "$LOG"
READY=0
for i in $(seq 1 90); do
  sleep 2
  curl -s -m3 "http://127.0.0.1:$PORT/v1/status" >/dev/null 2>&1 && { READY=1; break; }
  kill -0 $SRV 2>/dev/null || break
done
if [ $READY -ne 1 ]; then echo "SERVER_NOT_READY" >> "$LOG"; snap server_fail; exit 1; fi
echo "server_ready_after_s=$((i*2))" >> "$LOG"
snap server_ready

PROMPT="Nature documentary shot: a red fox trotting along a forest trail in golden
morning light, dappled sunlight through leaves, gentle handheld camera
following the fox, leaves drifting down, ambient forest sounds, birdsong,
cinematic shallow depth of field, 24fps."

gen() { # $1=label
  local L=$1 T0 STATE SECS ID J
  T0=$(date +%s)
  ID=$(curl -s -m10 -X POST "http://127.0.0.1:$PORT/v1/generations" \
    -F prompt="$PROMPT" -F steps=4 -F seed=42124 \
    -F width=1344 -F height=768 -F frames=124 \
    -F patch=minimax_h3_fasth3_vsa_datafree_patch_rank64.safetensors \
    | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])')
  echo "$L id=$ID submitted" >> "$LOG"
  for j in $(seq 1 900); do
    sleep 2
    J=$(curl -s -m5 "http://127.0.0.1:$PORT/v1/generations/$ID")
    STATE=$(echo "$J" | python3 -c 'import sys,json;d=json.load(sys.stdin);print(d.get("state",""))' 2>/dev/null)
    if [ "$STATE" = done ] || [ "$STATE" = failed ]; then
      SECS=$(echo "$J" | python3 -c 'import sys,json;d=json.load(sys.stdin);print(d.get("seconds"))' 2>/dev/null)
      break
    fi
  done
  local WALL=$(( $(date +%s) - T0 ))
  echo "$L id=$ID state=$STATE seconds=$SECS wall_s=$WALL" >> "$LOG"
  echo "$L|$STATE|$SECS|$WALL" >> "$OUT/t3_resident.tsv"
  snap "${L}_done"
}

gen T3_cold_req1
gen T3_warm_req2
gen T3_warm_req3

snap strata_after
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
echo "T3_RESIDENT_DONE rc=0 $(date)" >> "$LOG"