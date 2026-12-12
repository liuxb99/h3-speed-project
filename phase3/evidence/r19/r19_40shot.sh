#!/bin/zsh
# R19: 40-shot stress test. Prompts rotate std/dance/official, seed=42124 fixed, full spec.
# After shot 20: kill server, restart with SAME --jobs dir, verify prior job checkpoints survive
# (斷點續跑), then continue. Acceptance: 40/40 success, zero OOM, RSS trend plateaus (no leak),
# Strata healthy throughout. Memory sampled every 5 shots.
set -u
EVD=~/AI/h3-phase3/phase3/evidence/r19
JOBDIR=$EVD/jobs
mkdir -p $JOBDIR
MMH3=~/AI/h3-phase3/mm3-target/release/mmh3
LOGS=~/AI/h3-phase3/agent-b/logs
cd ~/AI/h3-phase3/agent-b/mmh3-src
PORT=7841

mem_sample() {
  local TAG=$1
  local PID=$(pgrep -f "mmh3 server --listen 127.0.0.1:$PORT" | head -1)
  local RSS=$(ps -o rss= -p $PID 2>/dev/null | tr -d ' ')
  local SWAP=$(sysctl -n vm.swapusage | grep -o 'used  *= *[0-9.]*[MG]' | head -1)
  echo "$TAG rss=${RSS:-NA}KB $SWAP $(date +%H:%M:%S)" >> $EVD/mem.log
}

start_server() {
  MMH3_POOL_LIMIT_GB=3 nohup $MMH3 server --listen 127.0.0.1:$PORT --jobs $JOBDIR \
    --models models --idle-unload 900 > $JOBDIR/server_$1.log 2>&1 &
  echo "server pid=$! ($1)" >> $EVD/mem.log
  for i in $(seq 1 60); do
    sleep 5
    if curl -sf -m 5 http://127.0.0.1:$PORT/v1/status >/dev/null 2>&1; then
      echo "ready after $((i*5))s ($1)" >> $EVD/mem.log; return 0
    fi
  done
  echo "STARTUP-FAIL ($1)" >> $EVD/mem.log; return 1
}

echo "=== R19 start $(date) ===" >> $EVD/mem.log
curl -s -m 5 http://127.0.0.1:8080/health >/dev/null && echo "strata-pre: OK" >> $EVD/mem.log || echo "strata-pre: FAIL" >> $EVD/mem.log

pkill -f "mmh3 server --listen 127.0.0.1:$PORT" 2>/dev/null; sleep 2
start_server run1 || exit 1
mem_sample after-startup

shot() {
  local N=$1 NAME=$2 PROMPT=$3
  local T0=$(date +%s)
  local RESP=$(curl -s -D - -o /dev/null -X POST http://127.0.0.1:$PORT/v1/generations \
    -F prompt-file=@$LOGS/${PROMPT}_prompt.txt \
    -F width=1344 -F height=768 -F frames=124 -F steps=4 \
    -F schedule=anyflow2 -F attention=sol -F sparse-start=0 -F sparse-tau=1.6 \
    -F seed=42124 \
    -F patch=anyflow2_4head_bank.safetensors \
    -F lora=anyflow2_h3_t2va_33b_4step_mmh3.safetensors)
  local ID=$(echo "$RESP" | grep -i '^location:' | tr -d '\r' | awk '{print $2}' | sed 's|.*/||')
  echo "shot$N($NAME) job=$ID" >> $EVD/mem.log
  if [ -z "$ID" ]; then echo "shot$N SUBMIT-FAIL" >> $EVD/mem.log; return 1; fi
  local i
  for i in {1..120}; do
    local ST=$(curl -s -m 5 http://127.0.0.1:$PORT/v1/generations/$ID | head -c 400)
    case "$ST" in
      *'"done"'*|*Done*) break;;
      *'"failed"'*|*Failed*) echo "shot$N FAILED: $ST" >> $EVD/mem.log; return 1;;
    esac
    sleep 5
  done
  local T1=$(date +%s)
  echo "shot$N E2E=$((T1-T0))s" >> $EVD/mem.log
  curl -s -m 60 -o $JOBDIR/shot$(printf %02d $N)_${NAME}.mp4 http://127.0.0.1:$PORT/v1/generations/$ID/video
  echo "shot$N bytes=$(stat -f%z $JOBDIR/shot$(printf %02d $N)_${NAME}.mp4 2>/dev/null)" >> $EVD/mem.log
}

PRIM=(std dance official)
FAILS=0
# shots 1-20
for N in {1..20}; do
  P=$PRIM[$(( (N-1) % 3 + 1 ))]
  shot $N $P $P || FAILS=$((FAILS+1))
  [ $((N % 5)) -eq 0 ] && mem_sample after-shot$N
done
# --- mid-run restart: kill server, verify checkpoints survive, continue ---
echo "RESTART-TEST: killing server after $N shots" >> $EVD/mem.log
BEFORE=$(ls $JOBDIR | grep -c '^[0-9a-f]' 2>/dev/null)
pkill -f "mmh3 server --listen 127.0.0.1:$PORT"; sleep 3
start_server run2 || exit 1
AFTER=$(ls $JOBDIR | grep -c '^[0-9a-f]' 2>/dev/null)
echo "RESTART-TEST: jobdirs before=$BEFORE after=$AFTER" >> $EVD/mem.log
mem_sample after-restart
# shots 21-40
for M in {21..40}; do
  P=$PRIM[$(( (M-1) % 3 + 1 ))]
  shot $M $P $P || FAILS=$((FAILS+1))
  [ $((M % 5)) -eq 0 ] && mem_sample after-shot$M
done

curl -s -m 5 http://127.0.0.1:8080/health >/dev/null && echo "strata-post: OK" >> $EVD/mem.log || echo "strata-post: FAIL" >> $EVD/mem.log
echo "TOTAL fails=$FAILS" >> $EVD/mem.log
mem_sample end
pkill -f "mmh3 server --listen 127.0.0.1:$PORT" 2>/dev/null
echo R19-DONE >> $EVD/mem.log