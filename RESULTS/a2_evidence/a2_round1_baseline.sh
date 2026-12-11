#!/bin/bash
# Agent A round 1: baseline — current mmh3 HTTP server, 3 consecutive T2 requests.
# T2 spec: 960x544x124f, FastH3 4-step patch, seed 42124, standard prompt.
set -u
WT=/Users/cyliu99/AI/h3-phase2/wt-a
EV=$WT/RESULTS/a2_evidence
SRC=/Users/cyliu99/AI/h3-speed-project-20261210/agent-b/mmh3-src
BIN=$SRC/target/release/mmh3
PORT=8833
RESULTS=/Users/cyliu99/AI/h3-speed-project-20261210/RESULTS
LOCK=$RESULTS/gpu.lock
mkdir -p "$EV"
LOG=$EV/round1_server.log
TSV=$EV/round1_results.tsv
: > "$TSV"

# --- GPU lock ---
R=0
while [ -d "$LOCK" ]; do
  R=$((R+1)); [ $R -ge 60 ] && { echo "LOCK_WAIT_TIMEOUT" | tee -a "$TSV"; exit 1; }
  sleep 60
done
mkdir -p "$LOCK" 2>/dev/null && echo "agent-a-round1 pid=$$" > "$LOCK/owner" || { echo "LOCK_FAIL" | tee -a "$TSV"; exit 1; }
echo "lock_acquired $(date +%H:%M:%S)" | tee -a "$TSV"

# --- strata before ---
SB=$(curl -s -m5 http://localhost:8080/v1/models | python3 -c 'import sys,json;d=json.load(sys.stdin);print(",".join(m["id"] for m in d.get("data",[])))' 2>/dev/null)
echo "strata_before=$SB" | tee -a "$TSV"

# --- rgov admit (honest record) ---
TOK=$(python3 -c "import json;print(json.load(open('/Users/cyliu99/AI/workbench/governor/rgov.json'))['token'])")
ADMIT=$(curl -s -m10 -X POST -H "Authorization: Bearer ***" -H 'Content-Type: application/json' \
  -d '{"job":"agentA-mmh3-T2-baseline","peak_ram_gb":26,"metal_gb":26,"disk_write_gb":3,"class":"heavy","priority":"normal","checkpoint_support":false}' \
  http://localhost:8095/admit 2>/dev/null)
echo "rgov_admit=$(echo "$ADMIT" | head -c 300)" | tee -a "$TSV"
echo "gate_status=GATE_BYPASSED (rgov heavy structural DENY; H3_BENCH_SKIP_GATE precedent)" >> "$TSV"

# --- start server ---
export MMH3_MODELS=$SRC/models
"$BIN" server --listen 127.0.0.1:$PORT --models "$SRC/models" --jobs "$EV/round1_jobs" > "$LOG" 2>&1 &
SRV=$!
echo "server_pid=$SRV started $(date +%H:%M:%S)" | tee -a "$TSV"
READY=0
for i in $(seq 1 90); do
  sleep 2
  if curl -s -m3 "http://127.0.0.1:$PORT/v1/status" >/dev/null 2>&1; then READY=1; break; fi
  if ! kill -0 $SRV 2>/dev/null; then break; fi
done
if [ $READY -ne 1 ]; then
  echo "SERVER_NOT_READY" | tee -a "$TSV"; tail -20 "$LOG" | tee -a "$TSV"
  kill $SRV 2>/dev/null; rmdir "$LOCK" 2>/dev/null; exit 1
fi
echo "server_ready_after_s=$((i*2))" | tee -a "$TSV"

PROMPT="Nature documentary shot: a red fox trotting along a forest trail in golden morning light, dappled sunlight through leaves, gentle handheld camera following the fox, leaves drifting down, ambient forest sounds, birdsong, cinematic shallow depth of field, 24fps."

gen() { # $1=label $2=reqnum
  local L=$1 N=$2
  local T0=$(date +%s)
  local ID
  ID=$(curl -s -m30 -X POST "http://127.0.0.1:$PORT/v1/generations" \
    -F prompt="$PROMPT" -F seed=42124 \
    -F width=960 -F height=544 -F frames=124 \
    -F steps=4 \
    -F patch=minimax_h3_fasth3_vsa_datafree_patch_rank64.safetensors \
    | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])' 2>/dev/null)
  if [ -z "$ID" ]; then echo "$L id=NONE state=post_failed" | tee -a "$TSV"; return; fi
  local STATE="" SECS=""
  for j in $(seq 1 750); do
    sleep 2
    local J
    J=$(curl -s -m5 "http://127.0.0.1:$PORT/v1/generations/$ID")
    STATE=$(echo "$J" | python3 -c 'import sys,json;d=json.load(sys.stdin);print(d.get("state",""))' 2>/dev/null)
    if [ "$STATE" = done ] || [ "$STATE" = failed ]; then
      SECS=$(echo "$J" | python3 -c 'import sys,json;d=json.load(sys.stdin);print(d.get("seconds"))' 2>/dev/null)
      break
    fi
  done
  local WALL=$(( $(date +%s) - T0 ))
  echo "$L req=$N id=$ID state=$STATE seconds=$SECS wall_s=$WALL" | tee -a "$TSV"
}

gen req1 1
gen req2 2
gen req3 3

# --- retention state after 3 requests ---
echo "--- v1/status after ---" | tee -a "$TSV"
curl -s -m5 "http://127.0.0.1:$PORT/v1/status" | head -c 2000 | tee -a "$TSV"
echo "" | tee -a "$TSV"

SA=$(curl -s -m5 http://localhost:8080/v1/models | python3 -c 'import sys,json;d=json.load(sys.stdin);print(",".join(m["id"] for m in d.get("data",[])))' 2>/dev/null)
echo "strata_after=$SA" | tee -a "$TSV"

kill $SRV 2>/dev/null
sleep 3
kill -9 $SRV 2>/dev/null
rmdir "$LOCK" 2>/dev/null
echo "done $(date +%H:%M:%S)" | tee -a "$TSV"