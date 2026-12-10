#!/bin/bash
# Agent E dispatcher v2: wait for rgov GO, then run mmh3 T2 cold+warm bench.
# mmh3 = only engine with fully local weights (agent-b/mmh3-src/models) + built CLI.
# Polls /admit every 300s, budget 3h (36 polls). Prints DISPATCH_DONE / GATE_TIMEOUT.
set -uo pipefail
ROOT=/Users/cyliu99/AI/h3-speed-project-20261210
HARNESS=$ROOT/agent-e/harness/run_bench.py
TOK=$(python3 -c "import json;print(json.load(open('/Users/cyliu99/AI/workbench/governor/rgov.json'))['token'])")
admit() {
  RESP=$(curl -s -m10 -X POST -H "Authorization: Bearer $TOK" -H 'Content-Type: application/json' \
    -d "{\"job\":\"$1\",\"peak_ram_gb\":26,\"metal_gb\":26,\"disk_write_gb\":3,\"class\":\"heavy\",\"priority\":\"normal\",\"checkpoint_support\":false}" \
    http://localhost:8095/admit 2>/dev/null) || echo ERR
  V=$(echo "$RESP" | python3 -c "import json,sys
try:
    d=json.load(sys.stdin); print(d.get('verdict','UNKNOWN'))
except Exception:
    print('UNKNOWN')" 2>/dev/null)
  [ "$V" = "UNKNOWN" ] && echo "  raw: ${RESP:0:200}" >&2
  echo "${V:-ERR}"
}
BUDGET=72
i=0
while [ $i -lt $BUDGET ]; do
  V=$(admit "agentE-mmh3-T2-dispatch")
  echo "$(date +%H:%M:%S) poll#$i verdict=$V"
  if [ "$V" = "GO" ] || [ "$V" = "ALLOW" ]; then
    echo "GATE_GO at poll#$i — starting mmh3 T2 cold"
    python3 "$HARNESS" --engine mmh3 --tier T2 --mode cold --tag mmh3_T2_cold_r1
    echo "COLD_EXIT=$?"
    V2=$(admit "agentE-mmh3-T2-warm")
    echo "warm-admit verdict=$V2"
    if [ "$V2" = "GO" ] || [ "$V2" = "ALLOW" ]; then
      python3 "$HARNESS" --engine mmh3 --tier T2 --mode warm --tag mmh3_T2_warm_r1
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