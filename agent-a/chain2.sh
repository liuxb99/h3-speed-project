#!/bin/bash
# Wait for chain.sh ALL DONE, then run resident-compare scenario t1-ssd and commit+push.
set -u
A=~/AI/h3-speed-project-20261210/agent-a
LOG=$A/chain.log
ROOT=~/AI/h3-metal/h3-metal
for i in $(seq 1 240); do
  if grep -q 'ALL DONE' "$LOG" 2>/dev/null; then break; fi
  sleep 120
done
echo "[chain2] start t1-ssd $(date -u +%FT%TZ)" >> "$LOG"
python3 "$A/bench_run.py" t1-ssd >> "$A/bench_t1-ssd.log" 2>&1
echo "[chain2] t1-ssd rc=$? $(date -u +%FT%TZ)" >> "$LOG"
cd "$ROOT" || exit 1
git add -A >> "$LOG" 2>&1
git -c user.name="agent-a" -c user.email="agent-a@local" commit -m "round 3: t1-ssd resident compare (agent-a)" >> "$LOG" 2>&1
git push fork agent-a/h3speed >> "$LOG" 2>&1
echo "[chain2] push rc=$? ALL DONE $(date -u +%FT%TZ)" >> "$LOG"