#!/bin/zsh
# R16b: 10-shot continuous generation acceptance (1344x768x124f, AnyFlow2 4-step, full audio).
# Prompts rotate std/dance/official, all seed=42124 (fixed-seed spec). Shot 11 repeats shot 1
# config for a cross-shot determinism PSNR check. Server default warm-sweep ON (R15b), POOL_LIMIT_GB=3.
# Acceptance: 10/10 success, zero OOM, stable timing, no leak growth, shot11 PSNR=inf vs shot1.
set -u
EVD=~/AI/h3-phase3/phase3/evidence/r16
JOBDIR=$EVD/jobs
mkdir -p $JOBDIR
MMH3=~/AI/h3-phase3/mm3-target/release/mmh3
LOGS=~/AI/h3-phase3/agent-b/logs
cd ~/AI/h3-phase3/agent-b/mmh3-src

mem_sample() {
  local TAG=$1
  local RSS=$(ps -o rss= -p $(pgrep -f 'mmh3 server --listen 127.0.0.1:7839' | head -1) 2>/dev/null | tr -d ' ')
  local SWAP=$(sysctl -n vm.swapusage | grep -o 'used  *= *[0-9.]*[MG]' | head -1)
  echo "$TAG rss=${RSS:-NA}KB $SWAP" >> $EVD/mem.log
}

echo "=== R16b start $(date) ===" >> $EVD/mem.log
curl -s -m 5 http://127.0.0.1:8080/health >/dev/null && echo "strata-pre: OK" >> $EVD/mem.log || echo "strata-pre: FAIL" >> $EVD/mem.log

pkill -f 'mmh3 server --listen 127.0.0.1:7839' 2>/dev/null; sleep 2

MMH3_POOL_LIMIT_GB=3 nohup $MMH3 server --listen 127.0.0.1:7839 --jobs $JOBDIR \
  --models models --idle-unload 900 > $JOBDIR/server.log 2>&1 &
echo "server pid=$!"

for i in $(seq 1 60); do
  sleep 5
  if curl -sf -m 5 http://127.0.0.1:7839/v1/status >/dev/null 2>&1; then echo "ready after $((i*5))s" >> $EVD/mem.log; break; fi
done
mem_sample "after-startup"

PRIM=(std dance official)
shot() {
  local N=$1 NAME=$2 PROMPT=$3 SEED=$4
  local T0=$(date +%s)
  local RESP=$(curl -s -D - -o /dev/null -X POST http://127.0.0.1:7839/v1/generations \
    -F prompt-file=@$LOGS/${PROMPT}_prompt.txt \
    -F width=1344 -F height=768 -F frames=124 -F steps=4 \
    -F schedule=anyflow2 -F attention=sol -F sparse-start=0 -F sparse-tau=1.6 \
    -F seed=$SEED \
    -F patch=anyflow2_4head_bank.safetensors \
    -F lora=anyflow2_h3_t2va_33b_4step_mmh3.safetensors)
  local ID=$(echo "$RESP" | grep -i '^location:' | tr -d '\r' | awk '{print $2}' | sed 's|.*/||')
  echo "shot$N($NAME) job=$ID" >> $EVD/mem.log
  if [ -z "$ID" ]; then echo "shot$N SUBMIT-FAIL" >> $EVD/mem.log; echo "$RESP" >> $JOBDIR/submit_fail_$NAME.log; return 1; fi
  local i
  for i in {1..120}; do
    local ST=$(curl -s -m 5 http://127.0.0.1:7839/v1/generations/$ID | head -c 400)
    case "$ST" in
      *'"done"'*|*Done*) break;;
      *'"failed"'*|*Failed*) echo "shot$N FAILED: $ST" >> $EVD/mem.log; return 1;;
    esac
    sleep 5
  done
  local T1=$(date +%s)
  echo "shot$N E2E=$((T1-T0))s" >> $EVD/mem.log
  curl -s -m 60 -o $JOBDIR/${NAME}.mp4 http://127.0.0.1:7839/v1/generations/$ID/video
  echo "shot$N bytes=$(stat -f%z $JOBDIR/${NAME}.mp4 2>/dev/null)" >> $EVD/mem.log
  mem_sample "after-shot$N"
}

N=1
for P in std dance official; do shot $N $P $P 42124; N=$((N+1)); done
for P in dance official std; do shot $N $P $P 42124; N=$((N+1)); done
for P in official std dance; do shot $N $P $P 42124; N=$((N+1)); done
# shot 10 repeats shot 1 (std, seed 42124) -> determinism PSNR check
shot 10 stdrep std 42124

curl -s -m 5 http://127.0.0.1:8080/health >/dev/null && echo "strata-post: OK" >> $EVD/mem.log || echo "strata-post: FAIL" >> $EVD/mem.log
mem_sample "end"
pkill -f 'mmh3 server --listen 127.0.0.1:7839' 2>/dev/null
echo R16B-DONE >> $EVD/mem.log