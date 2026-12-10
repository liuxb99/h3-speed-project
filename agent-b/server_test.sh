#!/bin/bash
# Agent B: mmh3 server resident-mode test (item 5). Cold vs warm on consecutive requests.
# Usage: ./server_test.sh PORT
set -u
PORT=${1:-8096}
AB=~/AI/h3-speed-project-20261210/agent-b
SRC=$AB/mmh3-src
BIN=$SRC/target/release/mmh3
LOG=$AB/logs/server_test.log
RESULTS=~/AI/h3-speed-project-20261210/RESULTS
LOCK=$RESULTS/gpu.lock

# wait for gpu lock fully released (max 30 min)
R=0
while [ -d "$LOCK" ]; do
  R=$((R+1)); [ $R -ge 30 ] && { echo "LOCK_WAIT_TIMEOUT"; exit 1; }
  sleep 60
done
mkdir -p "$LOCK" 2>/dev/null; echo agentb-server > "$LOCK/owner"

SB=$(curl -s -m5 http://localhost:8080/v1/models | python3 -c 'import sys,json;d=json.load(sys.stdin);print(",".join(m["id"] for m in d.get("data",[])))' 2>/dev/null)
echo "server_test port=$PORT strata_before=$SB" | tee "$LOG"

export MMH3_MODELS=$SRC/models
"$BIN" server --listen 127.0.0.1:$PORT --models "$SRC/models" > "$AB/logs/server_proc.log" 2>&1 &
SRV=$!
# wait for readiness (max 120s)
READY=0
for i in $(seq 1 60); do
  sleep 2
  if curl -s -m3 "http://127.0.0.1:$PORT/v1/status" >/dev/null 2>&1; then READY=1; break; fi
  if ! kill -0 $SRV 2>/dev/null; then break; fi
done
if [ $READY -ne 1 ]; then echo "SERVER_NOT_READY" | tee -a "$LOG"; kill $SRV 2>/dev/null; rmdir "$LOCK" 2>/dev/null; exit 1; fi
echo "server_ready_after_s=$((i*2))" | tee -a "$LOG"

PROMPT=$(cat "$AB/logs/std_prompt.txt" 2>/dev/null || echo "A calm harbor town at dawn, boats rocking on gentle water, seagulls calling, soft morning light.")

gen() { # $1=label ; prints id seconds
  local L=$1
  local ID
  ID=$(curl -s -m10 -X POST "http://127.0.0.1:$PORT/v1/generations" \
    -F prompt="$PROMPT" -F steps=2 -F seed=42124 \
    -F width=768 -F height=448 -F frames=49 \
    -F schedule=pih3 -F attention=sol -F sparse-start=0 \
    -F dwd=minimax_h3_pih3_2step_dwd.safetensors | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])')
  local T0=$(date +%s)
  local STATE="" SECS=""
  for j in $(seq 1 600); do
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
  echo "$L id=$ID state=$STATE seconds=$SECS wall_s=$WALL" | tee -a "$LOG"
  echo "$L|$STATE|$SECS|$WALL" >> "$AB/logs/server_test.tsv"
}

gen cold_req1
gen warm_req2
gen warm_req3

SA=$(curl -s -m5 http://localhost:8080/v1/models | python3 -c 'import sys,json;d=json.load(sys.stdin);print(",".join(m["id"] for m in d.get("data",[])))' 2>/dev/null)
echo "strata_after=$SA" | tee -a "$LOG"
kill $SRV 2>/dev/null
wait $SRV 2>/dev/null
[ "$(cat "$LOCK/owner" 2>/dev/null)" = agentb-server ] && rm -rf "$LOCK"
echo "SERVER_TEST_DONE rc=0" | tee -a "$LOG"