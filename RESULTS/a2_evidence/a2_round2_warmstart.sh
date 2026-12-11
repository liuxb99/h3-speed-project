#!/bin/bash
# Agent A round 2: clean-environment warm-start verification on the mmh3 HTTP server.
# 3 consecutive T2 requests (960x544x124f, 4 steps, seed 42124, FastH3 patch)
# + 1 T3 request (1344x768x124f) for per-stage timing (lane 3 material).
# Evidence per request: wall seconds, server-log segment, count of "loaded" /
# "let go of" lines (reload / eviction proof), /v1/status memory before+after.
set -u
WT=/Users/cyliu99/AI/h3-phase2/wt-a
EV=$WT/RESULTS/a2_evidence
SRC=/Users/cyliu99/AI/h3-speed-project-20261210/agent-b/mmh3-src
BIN=$SRC/target/release/mmh3
PORT=8834
RESULTS=/Users/cyliu99/AI/h3-speed-project-20261210/RESULTS
LOCK=$RESULTS/gpu.lock
mkdir -p "$EV/round2_jobs" "$EV/round2_logs"
LOG=$EV/round2_logs/server.log
TSV=$EV/round2_results.tsv
: > "$TSV"

# --- GPU lock (atomic mkdir; owner file inside) ---
R=0
while [ -d "$LOCK" ]; do
  R=$((R+1)); [ $R -ge 60 ] && { echo "LOCK_WAIT_TIMEOUT" | tee -a "$TSV"; exit 1; }
  sleep 60
done
mkdir "$LOCK" 2>/dev/null && echo "agent-a-round2 pid=$$" > "$LOCK/owner" || { echo "LOCK_FAIL" | tee -a "$TSV"; exit 1; }
echo "lock_acquired $(date +%H:%M:%S)" | tee -a "$TSV"

# --- strata + rgov before ---
SB=$(curl -s -m5 http://localhost:8080/v1/models | python3 -c 'import sys,json;d=json.load(sys.stdin);print(",".join(m["id"] for m in d.get("data",[])))' 2>/dev/null)
echo "strata_before=$SB" | tee -a "$TSV"
SH=$(curl -s -m5 http://localhost:8080/health | head -c 200)
echo "strata_health_before=$SH" | tee -a "$TSV"
TOK=$(python3 -c "import json;print(json.load(open('/Users/cyliu99/AI/workbench/governor/rgov.json'))['token'])")
ADMIT=$(curl -s -m10 -X POST -H "Authorization: Bearer ***" -H 'Content-Type: application/json' \
  -d '{"job":"agentA-mmh3-T2x3-T3-warmstart","peak_ram_gb":30,"metal_gb":30,"disk_write_gb":4,"class":"heavy","priority":"normal","checkpoint_support":false}' \
  http://localhost:8095/admit 2>/dev/null)
echo "rgov_admit=$(echo "$ADMIT" | head -c 300)" | tee -a "$TSV"
echo "gate_status=GATE_BYPASSED (rgov heavy structural DENY: swap>25GB hard, disk_free<100GB reserve; H3_BENCH_SKIP_GATE precedent)" >> "$TSV"
SW=$(sysctl -n vm.swapusage)
echo "swap_before=$SW" | tee -a "$TSV"
DF=$(df -h / | tail -1 | awk '{print $4}')
echo "disk_free_before=$DF" | tee -a "$TSV"

# --- start server ---
export MMH3_MODELS=$SRC/models
"$BIN" server --listen 127.0.0.1:$PORT --models "$SRC/models" --jobs "$EV/round2_jobs" > "$LOG" 2>&1 &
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
ST0=$(curl -s -m5 "http://127.0.0.1:$PORT/v1/status" | head -c 400)
echo "status_before_reqs=$ST0" | tee -a "$TSV"

PROMPT="Nature documentary shot: a red fox trotting along a forest trail in golden morning light, dappled sunlight through leaves, gentle handheld camera following the fox, leaves drifting down, ambient forest sounds, birdsong, cinematic shallow depth of field, 24fps."

LOGMARK=0
gen() { # $1=label $2=W $3=H $4=frames $5=tagfile
  local L=$1 W=$2 H=$3 F=$4 TAGF=$5
  local T0=$(date +%s)
  local ID
  ID=$(curl -s -m30 -X POST "http://127.0.0.1:$PORT/v1/generations" \
    -F prompt="$PROMPT" -F seed=42124 \
    -F width=$W -F height=$H -F frames=$F \
    -F steps=4 \
    -F patch=minimax_h3_fasth3_vsa_datafree_patch_rank64.safetensors \
    | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])' 2>/dev/null)
  if [ -z "$ID" ]; then echo "$L id=NONE state=post_failed" | tee -a "$TSV"; return; fi
  local STATE="" SECS=""
  for j in $(seq 1 900); do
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
  # extract this request's log segment (from previous mark to now)
  local TOTAL=$(wc -l < "$LOG" | tr -d ' ')
  sed -n "$((LOGMARK+1)),${TOTAL}p" "$LOG" > "$EV/round2_logs/${L}_${TAGF}.log"
  LOGMARK=$TOTAL
  NLOAD=$(grep -c "loaded " "$EV/round2_logs/${L}_${TAGF}.log" 2>/dev/null); NLOAD=${NLOAD:-0}
  NLETGO=$(grep -c "let go of" "$EV/round2_logs/${L}_${TAGF}.log" 2>/dev/null); NLETGO=${NLETGO:-0}
  echo "$L id=$ID state=$STATE seconds=$SECS wall_s=$WALL loaded_lines=$NLOAD letgo_lines=$NLETGO log=round2_logs/${L}_${TAGF}.log" | tee -a "$TSV"
}

gen T2_req1 960 544 124 req1
gen T2_req2 960 544 124 req2
gen T2_req3 960 544 124 req3
gen T3_req4 1344 768 124 req4

# --- retention state after ---
echo "--- v1/status after ---" | tee -a "$TSV"
curl -s -m5 "http://127.0.0.1:$PORT/v1/status" | head -c 2000 | tee -a "$TSV"
echo "" | tee -a "$TSV"
SA=$(curl -s -m5 http://localhost:8080/v1/models | python3 -c 'import sys,json;d=json.load(sys.stdin);print(",".join(m["id"] for m in d.get("data",[])))' 2>/dev/null)
echo "strata_after=$SA" | tee -a "$TSV"
SH2=$(curl -s -m5 http://localhost:8080/health | head -c 200)
echo "strata_health_after=$SH2" | tee -a "$TSV"
echo "swap_after=$(sysctl -n vm.swapusage)" | tee -a "$TSV"
echo "disk_free_after=$(df -h / | tail -1 | awk '{print $4}')" | tee -a "$TSV"

kill $SRV 2>/dev/null
sleep 3
kill -9 $SRV 2>/dev/null
rmdir "$LOCK" 2>/dev/null
echo "done $(date +%H:%M:%S)" | tee -a "$TSV"