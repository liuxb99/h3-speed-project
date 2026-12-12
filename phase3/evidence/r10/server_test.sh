#!/bin/zsh
# R10b: server-mode cold+warm E2E measurement (canonical QUALITY config, tau1.6)
set -u
cd ~/AI/h3-phase3/agent-b/mmh3-src
EVD=~/AI/h3-phase3/phase3/evidence/r10
JOBDIR=$EVD/jobs
mkdir -p $JOBDIR
MMH3=~/AI/h3-phase3/mm3-target/release/mmh3

# stop idle worker 5292 (phase3-owned) so the server holds the only model copy
kill 5292 2>/dev/null; sleep 2

nohup $MMH3 server --listen 127.0.0.1:7834 --jobs $JOBDIR --models models --idle-unload 900 > $JOBDIR/server.log 2>&1 &
SRV=$!
echo "server pid=$SRV"

# wait for readiness
for i in {1..90}; do
  curl -s -m 3 http://127.0.0.1:7834/v1/status >/dev/null 2>&1 && break
  sleep 2
done
curl -s -m 5 http://127.0.0.1:7834/v1/status | head -c 300; echo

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
  # fetch video artifact for the record
  curl -s -m 60 -o $EVD/${NAME}_server.mp4 http://127.0.0.1:7834/v1/generations/$ID/video
  ls -la $EVD/${NAME}_server.mp4
}

shot shotA_cold
sleep 5
shot shotB_warm
echo "R10B-DONE"