#!/bin/bash
# Agent A chain runner: wait for download DONE, then run all bench scenarios
# sequentially, then commit+push engine repo. Logs to agent-a/chain.log.
set -u
A=~/AI/h3-speed-project-20261210/agent-a
LOG=$A/chain.log
ROOT=~/AI/h3-metal/h3-metal
MARKER=~/AI/h3-metal/MiniMax-H3/DONE

echo "[chain] start $(date -u +%FT%TZ) pid=$$" >> "$LOG"

# 1. wait for download DONE marker (up to 6h)
for i in $(seq 1 72); do
  if [ -f "$MARKER" ]; then echo "[chain] download DONE marker found" >> "$LOG"; break; fi
  sleep 300
done
if [ ! -f "$MARKER" ]; then
  echo "[chain] TIMEOUT waiting for download; aborting" >> "$LOG"
  exit 1
fi

# 2. quick sanity: h3 --info must pass
"$ROOT/h3" --info -d ~/AI/h3-metal/MiniMax-H3 > "$A/info.log" 2>&1
echo "[chain] h3 --info rc=$?" >> "$LOG"

# 3. run scenarios in order (each does its own gate admit + gpu.lock)
for s in t1-fasth3 t1-official t1-standard t1-lightload t2 t3; do
  echo "[chain] scenario $s start $(date -u +%FT%TZ)" >> "$LOG"
  python3 "$A/bench_run.py" "$s" >> "$A/bench_${s}.log" 2>&1
  echo "[chain] scenario $s rc=$? $(date -u +%FT%TZ)" >> "$LOG"
done

# 4. commit + push
cd "$ROOT" || exit 1
git add -A >> "$LOG" 2>&1
git -c user.name="agent-a" -c user.email="agent-a@local" commit -m "round 2: bench results T1/T2/T3 (agent-a)" >> "$LOG" 2>&1
git push fork agent-a/h3speed >> "$LOG" 2>&1
echo "[chain] push rc=$?" >> "$LOG"
echo "[chain] ALL DONE $(date -u +%FT%TZ)" >> "$LOG"