#!/usr/bin/env bash
# agent-b bench runner: one mmh3 generate run, full measurement capture.
# usage: run_bench.sh <label> <tier> <prompt_mode:standard|official> <preset_args...>
# Appends parsed JSON line to RESULTS/b.jsonl; raw log to agent-b/logs/<label>.log
set -u
BASE=$HOME/AI/h3-speed-project-20261210
AGENT=$BASE/agent-b
SRC=$AGENT/mmh3-src
LOGS=$AGENT/logs
RESULTS=$BASE/RESULTS
mkdir -p "$LOGS" "$RESULTS"
export PATH=$HOME/.cargo/bin:$PATH
export MMH3_MODELS=$SRC/models

LABEL=$1; TIER=$2; PMODE=$3; shift 3
PRESET_ARGS="$*"

STD_PROMPT="Nature documentary shot: a red fox trotting along a forest trail in golden
morning light, dappled sunlight through leaves, gentle handheld camera
following the fox, leaves drifting down, ambient forest sounds, birdsong,
cinematic shallow depth of field, 24fps."

if [ "$PMODE" = standard ]; then
  printf '%s\n' "$STD_PROMPT" > "$LOGS/std_prompt.txt"
  PROMPT_FILE=$LOGS/std_prompt.txt; SEED=42124
else
  # official Makefile default prompt (Tokyo rain), seed 1
  printf '%s\n' "A woman in a yellow raincoat opens a clear umbrella on a neon-lit Tokyo street at night. Rain patters on the umbrella, with distant traffic and soft piano music." > "$LOGS/official_prompt.txt"
  PROMPT_FILE=$LOGS/official_prompt.txt; SEED=1
fi

STRATA_BEFORE=$(curl -s -m5 http://localhost:8080/v1/models | python3 -c 'import json,sys; d=json.load(sys.stdin); print(",".join(sorted(x["id"]+":"+x["status"]["value"] for x in d["data"])))' 2>/dev/null || echo ERR)
SWAP_BEFORE=$(sysctl -n vm.swapusage | awk '{print $6}' | tr -d 'M')
VMSTAT_BEFORE=$(vm_stat | awk '/Pages free/{f=$3}/Pages inactive/{i=$3}/Pages wired down/{w=$4}/Pages occupied by compressor/{c=$5}END{print f,i,w,c}' | tr -d ',.')
T0=$(date +%s)
echo "=== $LABEL tier=$TIER prompt=$PMODE preset: $PRESET_ARGS seed=$SEED ===" > "$LOGS/$LABEL.log"
echo "strata_before=$STRATA_BEFORE swap_before_mb=$SWAP_BEFORE" >> "$LOGS/$LABEL.log"

# GPU lock (per project protocol)
LOCK=$RESULTS/gpu.lock
RETRIES=0
while true; do
  if mkdir "$LOCK" 2>/dev/null; then echo agentb > "$LOCK/owner"; break; fi
  if [ "$(cat "$LOCK/owner" 2>/dev/null)" = agentb ]; then break; fi
  RETRIES=$((RETRIES+1)); [ $RETRIES -ge 30 ] && break
  sleep 60
done
echo agentb > "$LOCK/owner" 2>/dev/null

# peak RSS sampling in background
( while true; do
    ps ax -o rss=,command= | grep -m1 "[m]mh3 generate" | awk '{print $1}'
    sleep 2
  done > "$LOGS/$LABEL.rss" ) &
RSSPID=$!

START=$(python3 -c 'import time;print(f"{time.time():.3f}")')
"$SRC/target/release/mmh3" generate \
  --models "$SRC/models" \
  --prompt-file "$PROMPT_FILE" \
  --out "$LOGS/$LABEL.mp4" \
  --seed "$SEED" \
  $PRESET_ARGS >> "$LOGS/$LABEL.log" 2>&1
RC=$?
END=$(python3 -c 'import time;print(f"{time.time():.3f}")')
E2E=$(python3 -c "print(f'{$END-$START:.1f}')")
kill $RSSPID 2>/dev/null
PEAK_RSS_MB=$(sort -n "$LOGS/$LABEL.rss" 2>/dev/null | tail -1 | awk '{printf "%.0f", $1/1024}')
SWAP_AFTER=$(sysctl -n vm.swapusage | awk '{print $6}' | tr -d 'M')
VMSTAT_AFTER=$(vm_stat | awk '/Pages free/{f=$3}/Pages inactive/{i=$3}/Pages wired down/{w=$4}/Pages occupied by compressor/{c=$5}END{print f,i,w,c}' | tr -d ',.')
STRATA_AFTER=$(curl -s -m5 http://localhost:8080/v1/models | python3 -c 'import json,sys; d=json.load(sys.stdin); print(",".join(sorted(x["id"]+":"+x["status"]["value"] for x in d["data"])))' 2>/dev/null || echo ERR)
echo "e2e_s=$E2E rc=$RC peak_rss_mb=$PEAK_RSS_MB swap_after_mb=$SWAP_AFTER" >> "$LOGS/$LABEL.log"
echo "strata_after=$STRATA_AFTER vmstat_before=$VMSTAT_BEFORE vmstat_after=$VMSTAT_AFTER" >> "$LOGS/$LABEL.log"

# parse timings from log
python3 - "$LOGS/$LABEL.log" "$RESULTS/b.jsonl" <<'PYEOF'
import json, re, sys, datetime
log_path, out_path = sys.argv[1], sys.argv[2]
txt = open(log_path).read()
def grab(pat):
    m = re.findall(pat, txt)
    return m
te = grab(r"encoded \d+ prompt tokens[^\n]*in ([\d.]+) s")
steps = [float(x) for x in grab(r"step \d+/\d+[^\n]*in ([\d.]+) s")]
vid = grab(r"(?:decoded and submitted the video|refined and submitted the video)[^\n]*in ([\d.]+) s")
aud = grab(r"decoded the audio in ([\d.]+) s")
wrote = grab(r"wrote [^\n]+ in ([\d.]+) s")
e2e = re.search(r"e2e_s=([\d.]+)", txt)
rc = re.search(r"rc=(\d+)", txt)
sb = re.search(r"strata_before=(\S+)", txt); sa = re.search(r"strata_after=(\S+)", txt)
swap = re.search(r"swap_before_mb=(\d+)", txt); swapa = re.search(r"swap_after_mb=(\d+)", txt)
rss = re.search(r"peak_rss_mb=(\d+)", txt)
label = log_path.split("/")[-1].replace(".log","")
rec = {
 "ts": datetime.datetime.now().isoformat(timespec="seconds"),
 "agent": "b", "engine": "mmh3", "git": "mmh3-org/mmh3@master(codeload 2026-12-10)",
 "label": label, "tier": None,
 "te_s": float(te[0]) if te else None,
 "dit_steps": steps, "dit_mean_s": round(sum(steps)/len(steps),2) if steps else None,
 "video_stage_s": float(vid[0]) if vid else None,
 "audio_s": float(aud[0]) if aud else None,
 "encode_s": float(wrote[0]) if wrote else None,
 "e2e_s": float(e2e.group(1)) if e2e else None,
 "rc": int(rc.group(1)) if rc else None,
 "gpu_util": "UNKNOWN",
 "peak_rss_mb": int(rss.group(1)) if rss else None,
 "swap_gb_before": round(int(swap.group(1))/1024,1) if swap else None,
 "swap_gb_after": round(int(swapa.group(1))/1024,1) if swapa else None,
 "strata_before": sb.group(1) if sb else "ERR", "strata_after": sa.group(1) if sa else "ERR",
 "verdict": None, "notes": ""
}
# tier/preset/verdict from label conventions: label like T3_dwd etc passed via env-ish naming
tier_m = re.match(r"(T\d)_", label)
rec["tier"] = tier_m.group(1) if tier_m else None
if rec["rc"] == 0 and rec["e2e_s"]:
    rec["verdict"] = "PASS"
elif rec["rc"] != 0:
    rec["verdict"] = "FAIL"
open(out_path, "a").write(json.dumps(rec, ensure_ascii=False)+"\n")
print(json.dumps(rec, ensure_ascii=False))
PYEOF

# release lock
rm -f "$LOCK/owner"
rmdir "$LOCK" 2>/dev/null || true
exit $RC