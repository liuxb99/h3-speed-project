#!/bin/bash
# Agent E dispatcher: wait for rgov GO, then run h3-metal T2 cold+warm bench.
# Polls /admit every 300s, budget 3h (36 polls). Prints DISPATCH_DONE / GATE_TIMEOUT.
set -uo pipefail
ROOT=/Users/cyliu99/AI/h3-speed-project-20261210
HARNESS=$ROOT/agent-e/harness/run_bench.py
TOK=$(python3 -c "import json;print(json.load(open('/Users/cyliu99/AI/workbench/governor/rgov.json'))['token'])")
admit() {
  curl -s -m10 -X POST -H "authorization: Bearer $TOK" -H 'Content-Type: application/json' \
    -d "{\"job\":\"$1\",\"peak_ram_gb\":24,\"metal_gb\":24,\"disk_write_gb\":4,\"class\":\"heavy\",\"priority\":\"normal\",\"checkpoint_support\":false}" \
    http://localhost:8095/admit | python3 -c "import json,sys;print(json.load(sys.stdin).get('verdict','UNKNOWN'))" 2>/dev/null || echo ERR
}
BUDGET=36
i=0
while [ $i -lt $BUDGET ]; do
  V=$(admit "agentE-h3metal-T2-dispatch")
  echo "$(date +%H:%M:%S) poll#$i verdict=$V"
  if [ "$V" = "GO" ]; then
    echo "GATE_GO at poll#$i — starting h3-metal T2 cold"
    python3 "$HARNESS" --engine h3-metal --tier T2 --mode cold --tag h3metal_T2_cold_r1
    echo "COLD_EXIT=$?"
    # re-admit for the warm run (verdict only valid per snapshot)
    V2=$(admit "agentE-h3metal-T2-warm")
    echo "warm-admit verdict=$V2"
    if [ "$V2" = "GO" ]; then
      python3 "$HARNESS" --engine h3-metal --tier T2 --mode warm --tag h3metal_T2_warm_r1
      echo "WARM_EXIT=$?"
    else
      echo "WARM_SKIPPED verdict=$V2"
    fi
    echo "DISPATCH_DONE"
    exit 0
  fi
  i=$((i+1))
  sleep 300
done
echo "GATE_TIMEOUT after $BUDGET polls"