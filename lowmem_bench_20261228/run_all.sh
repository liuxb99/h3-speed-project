#!/bin/bash
# Single-path 124f benchmark: AnyFlow2 baseline -> FastH3 -> piH3 -> PDMD
set -u
ROOT="$HOME/AI/h3-speed-project-20261210/agent-b/mmh3-src"
OUT="$HOME/AI/h3-speed-project-20261210/lowmem_bench_20261228"
mkdir -p "$OUT"
cd "$ROOT"
PROMPT="$HOME/AI/h3-speed-project-20261210/agent-b/logs/std_prompt.txt"

sample() { # $1 tag $2 pid
  while kill -0 "$2" 2>/dev/null; do
    ps -o rss=,vsz= -p "$2" 2>/dev/null | awk -v t="$1" '{print t, "rss_kb", $1, "vsz_kb", $2}' >> "$OUT/samples.log"
    vm_stat 2>/dev/null | awk '/Pages free:|Pages stored in compressor:|Pages occupied by compressor:|Pages wired down:/{print t, $0}' >> "$OUT/samples.log"
    sleep 2
  done
}

run_recipe() { # $1 name, rest args
  local name="$1"; shift
  echo "=== $name START $(date '+%F %T') ===" | tee -a "$OUT/run.log"
  : > "$OUT/samples_$name.log"
  /usr/bin/time -l "$ROOT/target/release/mmh3" generate --prompt-file "$PROMPT" \
    --width 1344 --height 768 --frames 124 --seed 42124 --models "$ROOT/models" \
    "$@" --out "$OUT/${name}_124f.mp4" > "$OUT/${name}.log" 2> "$OUT/${name}.time"
  local rc=$?
  echo "=== $name END rc=$rc $(date '+%F %T') ===" | tee -a "$OUT/run.log"
  grep -E "maximum resident|elapsed|user|system" "$OUT/${name}.time" >> "$OUT/run.log" 2>/dev/null
  ls -lh "$OUT/${name}_124f.mp4" 2>/dev/null >> "$OUT/run.log"
  ffprobe -v error -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames -show_entries format=duration -of default=noprint_wrappers=1 "$OUT/${name}_124f.mp4" 2>/dev/null >> "$OUT/run.log"
}

run_recipe anyflow2 --steps 4 --schedule anyflow2 --attention sol --sparse-start 0 --sparse-tau 1.6 \
  --patch anyflow2_4head_bank.safetensors --lora anyflow2_h3_t2va_33b_4step_mmh3.safetensors
run_recipe fasth3 --steps 4 --patch minimax_h3_fasth3_vsa_datafree_patch_rank64.safetensors
run_recipe pih3 --schedule pih3 --steps 2 --attention sol --sparse-start 0 \
  --patch minimax_h3_pih3_2step.safetensors
run_recipe pdmd --steps 2 --shift-video 12 --shift-audio 3 --attention sol --sparse-start 0 \
  --lora models/loras/minimax_h3_pdmd_2step_lora_rank128_bf16.safetensors
echo DONE >> "$OUT/run.log"
