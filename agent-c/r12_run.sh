#!/bin/bash
# R12 full-length runner: $1 = tag (e.g. t3_cold), $2 = width, $3 = height, $4 = frames
set -u
TAG="$1"; W="$2"; H="$3"; FR="$4"
SRC=~/AI/h3-speed-project-20261210/agent-b/mmh3-src
SCR=~/.hermes/cache/scratch
OUT="$SCR/anyflow2_r12_${TAG}.mp4"
LOG="$SCR/anyflow2_r12_${TAG}.log"
cd "$SRC" || exit 1
echo "=== R12 $TAG start $(date '+%F %T') ===" > "$LOG"
echo "--- pre: swap/disk/strata ---" >> "$LOG"
sysctl vm.swapusage >> "$LOG" 2>&1
df -h /System/Volumes/Data | tail -1 >> "$LOG"
curl -s -m 5 http://127.0.0.1:8080/health >> "$LOG"; echo >> "$LOG"
T0=$(date +%s)
./target/release/mmh3 generate \
  --prompt-file "$SCR/r12_prompt.txt" \
  --seed 42124 \
  --width "$W" --height "$H" --frames "$FR" \
  --steps 4 --schedule anyflow2 \
  --attention sol --sparse-start 0 \
  --patch anyflow2_4head_bank.safetensors \
  --lora anyflow2_h3_t2va_33b_4step_mmh3.safetensors \
  --models models \
  --out "$OUT" >> "$LOG" 2>&1
EXIT=$?
T1=$(date +%s)
echo "EXIT=$EXIT E2E_WALL_S=$((T1-T0))" >> "$LOG"
echo "--- post: swap/disk/strata ---" >> "$LOG"
sysctl vm.swapusage >> "$LOG" 2>&1
df -h /System/Volumes/Data | tail -1 >> "$LOG"
curl -s -m 5 http://127.0.0.1:8080/health >> "$LOG"; echo >> "$LOG"
if [ $EXIT -eq 0 ]; then
  echo "--- ffprobe ---" >> "$LOG"
  ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=codec_name,width,height,nb_read_frames,avg_frame_rate -show_entries format=duration -of default=noprint_wrappers=1 "$OUT" >> "$LOG" 2>&1
  ffprobe -v error -select_streams a:0 -show_entries stream=codec_name,sample_rate,channels -of default=noprint_wrappers=1 "$OUT" >> "$LOG" 2>&1
  ls -la "$OUT" >> "$LOG"
fi
echo "=== R12 $TAG done $(date '+%F %T') exit=$EXIT ===" >> "$LOG"
tail -30 "$LOG"