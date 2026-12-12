#!/bin/zsh
# R14: leader-local VAE decode on the server.
# Hypothesis: the server's auto in-process worker takes CAPABILITY_DECODE_VIDEO, so VAE runs
# as 7 chunk IPC round-trips (24.8-25.9s). Restricting the local worker's units to
# TE|DIT (9) leaves DECODE_VIDEO unheld -> leader loads the VAE itself and decodes in a
# single GPU-resident pass (CLI path, 22.4s). Expected gain: -2.4 to -3.5s per shot.
# All other knobs identical to R13: POOL_LIMIT_GB=3, tau=1.6, VAE_BATCH=default(12).
set -u
EVD=~/AI/h3-phase3/phase3/evidence/r14
JOBDIR=$EVD/jobs
mkdir -p $JOBDIR
MMH3=~/AI/h3-phase3/mm3-target/release/mmh3
cd ~/AI/h3-phase3/agent-b/mmh3-src

pkill -f 'mmh3 server --listen 127.0.0.1:7836' 2>/dev/null; sleep 2

MMH3_POOL_LIMIT_GB=3 nohup $MMH3 server --listen 127.0.0.1:7836 --jobs $JOBDIR \
  --models models --idle-unload 900 --local-worker --worker-units steps,prompt,audio \
  > $JOBDIR/server.log 2>&1 &
SRV=$!
echo "server pid=$SRV units=steps,prompt,audio (video->leader)"

for i in $(seq 1 60); do
  sleep 5
  if curl -sf -m 5 http://127.0.0.1:7836/v1/status >/dev/null 2>&1; then echo "ready after $((i*5))s"; break; fi
done

shot() {
  local NAME=$1
  local T0=$(date +%s)
  local RESP=$(curl -s -D - -o /dev/null -X POST http://127.0.0.1:7836/v1/generations \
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
    local ST=$(curl -s -m 5 http://127.0.0.1:7836/v1/generations/$ID | head -c 400)
    case "$ST" in
      *'"done"'*|*Done*) break;;
      *'"failed"'*|*Failed*) echo "$NAME FAILED: $ST"; return 1;;
    esac
    sleep 5
  done
  local T1=$(date +%s)
  echo "$NAME E2E=$((T1-T0))s"
  curl -s -m 60 -o $JOBDIR/${NAME}_server.mp4 http://127.0.0.1:7836/v1/generations/$ID/video
  ls -la $JOBDIR/${NAME}_server.mp4
}

shot shotR14_cold
sleep 5
shot shotR14_warm1
sleep 5
shot shotR14_warm2

pkill -f 'mmh3 server --listen 127.0.0.1:7836' 2>/dev/null
echo R14-SERVER-DONE