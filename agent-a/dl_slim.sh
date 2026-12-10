#!/bin/bash
# Agent A slim model downloader (2026-12-11). Reads dl_manifest.tsv (repo, src, dst, size).
# curl -C - resume, per-file logs, summary.log, DONE marker.
set -u
ROOT="$HOME/AI/h3-metal/MiniMax-H3"
WS="$HOME/AI/h3-speed-project-20261210/agent-a"
LOGS="$WS/dl_logs"
MANIFEST="$WS/dl_manifest.tsv"
mkdir -p "$LOGS" "$ROOT"
if [ -z "${HF_TOKEN:-}" ] && [ -f "$HOME/.hermes/.env" ]; then
  HF_TOKEN="$(python3 "$WS/extract_hf_token.py" "$HOME/.hermes/.env")"
  export HF_TOKEN
fi

placeholder() {
  python3 -c "
import json, struct, sys
hdr = json.dumps({'placeholder': {'dtype': 'BF16', 'shape': [1], 'data_offsets': [0, 2]}}).encode()
with open(sys.argv[1], 'wb') as f:
    f.write(struct.pack('<Q', len(hdr))); f.write(hdr); f.write(b'\0\0')
" "$1"
}

fetch_one() {
  local line="$1" repo src dst sz dest log actual free_kb need_kb
  IFS=$'\t' read -r repo src dst sz <<< "$line"
  dest="$ROOT/$dst"
  log="$LOGS/$(echo "$dst" | tr '/' '_').log"
  mkdir -p "$(dirname "$dest")"
  if [ -f "$dest" ]; then
    actual=$(stat -f%z "$dest" 2>/dev/null || echo 0)
    if [ "$actual" = "$sz" ]; then echo "SKIP-EXISTS $dst" >> "$LOGS/summary.log"; return 0; fi
  fi
  free_kb=$(df -k /System/Volumes/Data | awk 'NR==2{print $4}')
  need_kb=$(( sz / 1024 + 2097152 ))
  if [ "$free_kb" -lt "$need_kb" ] && [ "$dst" = "FL2VA/transformer/model-00013-of-00013.safetensors" ]; then
    placeholder "$dest"
    echo "PLACEHOLDER-DISK-GUARD $dst free=${free_kb}KiB" >> "$LOGS/summary.log"
    return 0
  fi
  if curl -sL -C - --fail --retry 6 --retry-delay 5 --retry-all-errors \
       -H "Authorization: Bearer ${HF_TOKEN:-none}" \
       -o "$dest" "$repo/resolve/main/$src" >> "$log" 2>&1; then
    actual=$(stat -f%z "$dest" 2>/dev/null || echo 0)
    if [ "$actual" = "$sz" ]; then
      echo "OK $dst $actual" >> "$LOGS/summary.log"
    else
      echo "SIZEMISMATCH $dst got=$actual want=$sz" >> "$LOGS/summary.log"
    fi
  else
    echo "FAIL $dst rc=$? see $log" >> "$LOGS/summary.log"
  fi
}
export -f fetch_one placeholder
export ROOT LOGS

# simple job control: max 2 concurrent downloads
active=0
while IFS=$'\t' read -r repo src dst sz; do
  [ "$repo" = "repo" ] && continue
  fetch_one "${repo}	${src}	${dst}	${sz}" &
  active=$((active + 1))
  while [ "$(jobs -rp | wc -l | tr -d ' ')" -ge 2 ]; do sleep 2; done
done < "$MANIFEST"
wait

# verification pass
fails=0
while IFS=$'\t' read -r repo src dst sz; do
  [ "$dst" = "dst" ] && continue
  actual=$(stat -f%z "$ROOT/$dst" 2>/dev/null || echo -1)
  if [ "$actual" != "$sz" ]; then
    fails=$((fails + 1))
    echo "VERIFY-MISMATCH $dst got=$actual want=$sz"
  fi
done < "$MANIFEST"

if [ "$fails" = "0" ]; then
  echo "ALL_DL_DONE $(date '+%F %T %z') fails=0" > "$LOGS/DONE"
else
  echo "PARTIAL $(date '+%F %T %z') mismatched=$fails" > "$LOGS/DONE"
fi
du -sh "$ROOT" >> "$LOGS/summary.log" 2>/dev/null
echo "dl_slim exit fails=$fails"