#!/usr/bin/env bash
# rgov /admit helper for agent-b heavy jobs. usage: admit.sh <job> <peak_ram_gb> <metal_gb> <class>
set -u
TOKEN=*** -o '"token": *"[^"]*"' "$HOME/AI/workbench/governor/rgov.json" | sed 's/.*: *"//;s/"$//')
JOB=${1:-agent-b-mmh3}
RAM=${2:-40}
METAL=${3:-30}
CLASS=${4:-heavy}
curl -s -m10 -X POST http://localhost:8095/admit \
  -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d "{\"job\":\"$JOB\",\"peak_ram_gb\":$RAM,\"metal_gb\":$METAL,\"disk_write_gb\":5,\"class\":\"$CLASS\",\"priority\":\"normal\",\"checkpoint_support\":true}"
echo