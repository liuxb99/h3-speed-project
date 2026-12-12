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
  if curl -sf http://127.0.0.1:7834/v1/status >/dev/null 2>&1; then echo "ready after $((i*5))s"; break; fi
done

shot() {
  local n=$1
  local t0=$(date +%s)
  curl -sf -X POST http://127.0.0.1:7834/v1/generations \
    -F prompt-file=@../logs/std_prompt.txt \
    -F width=1344 -F height=768 -F frames=124 \
    -F steps=4 -F schedule=anyflow2 \
    -F attention=sol -F sparse-start=0 -F sparse-tau=1.6 \
    -F patch=anyflow2_4head_bank.safetensors \
    -F lora=anyflow2_h3_t2va_33b_4step_mmh3.safetensors \
    -F seed=42124 -o $JOBDIR/shot$n.mp4 > $JOBDIR/shot$n.curl 2>&1
  local t1=$(date +%s)
  echo "SHOT$n E2E=$((t1-t0))s"
}

shot 1
shot 2
shot 3

pkill -f 'mmh3 server --listen 127.0.0.1:7834' 2>/dev/null
echo R10C-SERVER-DONE