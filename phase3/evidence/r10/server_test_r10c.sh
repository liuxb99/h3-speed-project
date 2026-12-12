#!/bin/zsh
# R10c: server-mode steady-state test with reduced pool limit (MMH3_POOL_LIMIT_GB=3)
# 3 consecutive identical shots: cold + warm + warm. Measures whether eviction churn
# (TE re-fault 15.3s, step0 40.3s) disappears when the resident set fits uncompressed.
set -u
EVD=~/AI/h3-phase3/phase3/evidence/r10
JOBDIR=$EVD/jobs_r10c
mkdir -p $JOBDIR
MMH3=~/AI/h3-phase3/mm3-target/release/mmh3
cd ~/AI/h3-phase3/agent-b/mmh3-src

pkill -f 'mmh3 server --listen 127.0.0.1:7834' 2>/dev/null; sleep 2

MMH3_POOL_LIMIT_GB=3 nohup $MMH3 server --listen 127.0.0.1:7834 --jobs $JOBDIR \
  --models models --idle-unload 900 > $JOBDIR/server.log 2>&1 &
SRV=$!
echo "server pid=$SRV pool_limit=3GB"

# wait for readiness
for i in $(seq 1 60); do
  sleep 5
  if curl -sf -m 5 http://127.0.0.1:7834/v1/status >/dev/null 2>&1; then echo "ready after $((i*5))s"; break; fi
done

# Async API: POST returns receipt+Location; poll /v1/generations/$ID until done; fetch /video.
shot() {
  local NAME=$1
  local T0=$(date +%s)
  local RESP=$(curl -s -D - -o /dev/null -X POST http://127.0.0.1:7834/v1/generations \
    -F prompt-file=@../logs/std_prompt.txt \
    -F width=1344 -F height=768 -F frames=124 -F steps=4 \
    -F schedule=anyflow2 -F attention=sol -F sparse-start=0 -F sparse-tau=1.6 \
    -F seed=42124 \
    -F patch=anyflow2_4head_bank.safetensors \
    -F lora=anyflow2_h3_t2va_33b_4step_mmh3.safetensors)
  local LOC=$(echo "$RESP" | grep -i '^location:' | tr -d '\r' | awk '{print $2}')
  local ID=$(echo "$LOC" | sed 's|.*/||')
  echo "$NAME job=$ID"
  if [ -z "$ID" ]; then echo "$NAME SUBMIT-FAIL"; echo "$RESP" | head -20; return 1; fi
  local i
  for i in {1..120}; do
    local ST=$(curl -s -m 5 http://127.0.0.1:7834/v1/generations/$ID | head -c 400)
    case "$ST" in
      *'"done"'*|*Done*) break;;
      *'"failed"'*|*Failed*) echo "$NAME FAILED: $ST"; return 1;;
    esac
    sleep 5
  done
  local T1=$(date +%s)
  echo "$NAME E2E=$((T1-T0))s"
  curl -s -m 60 -o $JOBDIR/${NAME}_server.mp4 http://127.0.0.1:7834/v1/generations/$ID/video
  ls -la $JOBDIR/${NAME}_server.mp4
}

shot shotC1_cold
sleep 5
shot shotC2_warm
sleep 5
shot shotC3_warm

pkill -f 'mmh3 server --listen 127.0.0.1:7834' 2>/dev/null
echo R10C-SERVER-DONE