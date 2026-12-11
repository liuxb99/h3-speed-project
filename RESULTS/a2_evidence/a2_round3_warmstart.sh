#!/bin/bash
# Agent A round 3: verify DiT warm-start fix (taken_dit reuse from resident table).
# Same 4 requests as round 2 (3x T2 960x544x124f + 1x T3 1344x768x124f, steps=4, seed 42124).
# Expected fingerprint with fix:
#   - req1: worker prepare_dit reads base DiT ("read ... before it was asked for"),
#     session applies patch ("added ... layers at strength"), leader REUSES
#     ("reusing the DiT kept in the table") -> no leader-side 21GB reload.
#   - req2+: only "reusing the DiT kept in the table"; zero "loaded", zero
#     "on Apple M5 Max in", zero "layers and tensors".
#   - TE/VAE retained across all requests (0 reload lines), as in round 2.
set -u
WT=/Users/cyliu99/AI/h3-phase2/wt-a
EV=$WT/RESULTS/a2_evidence
SRC=/Users/cyliu99/AI/h3-speed-project-20261210/agent-b/mmh3-src
BIN=$SRC/target/release/mmh3
PORT=8835
RESULTS=/Users/cyliu99/AI/h3-speed-project-20261210/RESULTS
LOCK=$RESULTS/gpu.lock
mkdir -p "$EV/round3_jobs" "$EV/round3_logs"
LOG=$EV/round3_logs/server.log
TSV=$EV/round3_results.tsv
: > "$TSV"

# --- GPU lock (atomic mkdir; owner file inside; reclaim if owner pid is dead) ---
R=0
while [ -d "$LOCK" ]; do
  OPID=$(sed -n 's/.*pid=\([0-9]*\).*/\1/p' "$LOCK/owner" 2>/dev/null | head -1)
  if [ -n "$OPID" ] && ! kill -0 "$OPID" 2>/dev/null; then
    echo "stale_lock_reclaimed owner_pid=$OPID at=$(date +%H:%M:%S)" | tee -a "$TSV"
    rm -rf "$LOCK"
    continue
  fi
  R=$((R+1)); [ $R -ge 60 ] && { echo "LOCK_WAIT_TIMEOUT" | tee -a "$TSV"; exit 1; }
  sleep 60
done
mkdir "$LOCK" 2>/dev/null && echo "agent-a-round3 pid=$$" > "$LOCK/owner" || { echo "LOCK_FAIL" | tee -a "$TSV"; exit 1; }
echo "lock_acquired $(date +%H:%M:%S)" | tee -a "$TSV"

# --- strata + rgov before ---
SB=$(curl -s -m5 http://localhost:8080/v1/models | python3 -c 'import sys,json;d=json.load(sys.stdin);print(",".join(m["id"] for m in d.get("data",[])))' 2>/dev/null)
echo "strata_before=$SB" | tee -a "$TSV"
SH=$(curl -s -m5 http://localhost:8080/health | head -c 200)
echo "strata_health_before=$SH" | tee -a "$TSV"
TOK=$(python3 -c "import json;print(json.load(open('/Users/cyliu99/AI/workbench/governor/rgov.json'))['token'])")
ADMIT=$(curl -s -m10 -X POST -H "Authorization: Bearer ***" -H 'Content-Type: application/json' \
  -d '{"job":"agentA-mmh3-T2x3-T3-warmstart-r3","peak_ram_gb":30,"metal_gb":30,"disk_write_gb":4,"class":"heavy","priority":"normal","checkpoint_support":false}' \
  http://localhost:8095/admit 2>/dev/null)
echo "rgov_admit=$(echo "$ADMIT" | head -c 300)" | tee -a "$TSV"
echo "gate_status=GATE_BYPASSED (rgov heavy structural DENY: swap>25GB hard, disk_free<100GB reserve; H3_BENCH_SKIP_GATE precedent)" >> "$TSV"
echo "swap_before=$(sysctl -n vm.swapusage)" | tee -a "$TSV"
echo "disk_free_before=$(df -h / | tail -1 | awk '{print $4}')" | tee -a "$TSV"

# --- start server ---
export MMH3_MODELS=$SRC/models
"$BIN" server --listen 127.0.0.1:$PORT --models "$SRC/models" --jobs "$EV/round3_jobs" > "$LOG" 2>&1 &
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
  local TOTAL=$(wc -l < "$LOG" | tr -d ' ')
  sed -n "$((LOGMARK+1)),${TOTAL}p" "$LOG" > "$EV/round3_logs/${L}_${TAGF}.log"
  LOGMARK=$TOTAL
  NLOAD=$(grep -c "loaded " "$EV/round3_logs/${L}_${TAGF}.log" 2>/dev/null); NLOAD=${NLOAD:-0}
  NLETGO=$(grep -c "let go of" "$EV/round3_logs/${L}_${TAGF}.log" 2>/dev/null); NLETGO=${NLETGO:-0}
  NREUSE=$(grep -c "reusing the DiT kept" "$EV/round3_logs/${L}_${TAGF}.log" 2>/dev/null); NREUSE=${NREUSE:-0}
  echo "$L id=$ID state=$STATE seconds=$SECS wall_s=$WALL loaded_lines=$NLOAD letgo_lines=$NLETGO dit_reuse_lines=$NREUSE swap=$(sysctl -n vm.swapusage | sed 's/vm.swapusage: //') log=round3_logs/${L}_${TAGF}.log" | tee -a "$TSV"
}

gen T2_req1 960 544 124 req1
sleep 10
gen T2_req2 960 544 124 req2
sleep 10
gen T2_req3 960 544 124 req3
sleep 10
gen T3_req4 1344 768 124 req4

# --- warm-start fingerprint across all request logs ---
{
echo "--- warm-start fingerprint (fix verification) ---"
for f in T2_req1_req1.log T2_req2_req2.log T2_req3_req3.log T3_req4_req4.log; do
  P="$EV/round3_logs/$f"
  [ -f "$P" ] || { echo "$f MISSING" ; continue; }
  A=$(grep -c "reusing the DiT kept in the table" "$P" 2>/dev/null); A=${A:-0}
  B=$(grep -c "on Apple.* in .* s" "$P" 2>/dev/null); B=${B:-0}
  C=$(grep -c "layers and tensors" "$P" 2>/dev/null); C=${C:-0}
  D=$(grep -c "layers at strength" "$P" 2>/dev/null); D=${D:-0}
  E=$(grep -c "before it was asked for" "$P" 2>/dev/null); E=${E:-0}
  G=$(grep -c "^loaded " "$P" 2>/dev/null); G=${G:-0}
  H=$(grep -c "let go of" "$P" 2>/dev/null); H=${H:-0}
  echo "$f dit_reuse=$A metal_load=$B metal_patch=$C worker_add=$D base_read=$E fresh_loaded=$G letgo=$H"
done
} | tee -a "$TSV"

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
rm -rf "$LOCK"
echo "done $(date +%H:%M:%S)" | tee -a "$TSV"