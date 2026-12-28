#!/bin/bash
set -u
ROOT="$HOME/AI/h3-speed-project-20261210/agent-b/mmh3-src"
OUT="$HOME/AI/h3-speed-project-20261210/lowmem_bench_20261228"
cd "$ROOT"
# 1. I2V: first frame = anyflow2 frame 62, piH3 2-step
printf 'A red fox trotting along a forest trail, photorealistic, golden-hour backlight, camera following, 24 fps motion.\n' > "$OUT/prompt_i2v.txt"
/usr/bin/time -l "$ROOT/target/release/mmh3" generate --prompt-file "$OUT/prompt_i2v.txt" \
  --width 1344 --height 768 --frames 124 --seed 42124 --models "$ROOT/models" \
  --schedule pih3 --steps 2 --attention sol --sparse-start 0 \
  --patch minimax_h3_pih3_2step.safetensors --first-frame "$OUT/anyflow2_frame62.jpg" \
  --out "$OUT/i2v_pih3_124f.mp4" > "$OUT/i2v.log" 2> "$OUT/i2v.time"; echo "I2V rc=$? $(date '+%T')" | tee -a "$OUT/phase3.log"
# 2. Single-person pose dance, piH3 2-step
printf 'One woman in a flowing red traditional Chinese dance costume performing an elegant solo pose dance on a stone plaza at dusk, graceful arm poses, synchronized footwork, photorealistic, 24 fps.\n' > "$OUT/prompt_solo.txt"
/usr/bin/time -l "$ROOT/target/release/mmh3" generate --prompt-file "$OUT/prompt_solo.txt" \
  --width 1344 --height 768 --frames 124 --seed 42125 --models "$ROOT/models" \
  --schedule pih3 --steps 2 --attention sol --sparse-start 0 \
  --patch minimax_h3_pih3_2step.safetensors --out "$OUT/solo_pose_pih3_124f.mp4" > "$OUT/solo.log" 2> "$OUT/solo.time"; echo "SOLO rc=$? $(date '+%T')" | tee -a "$OUT/phase3.log"
# 3. Multi-person pose dance (two women), piH3 2-step
printf 'Two women in matching flowing red traditional Chinese dance costumes performing a synchronized duet pose dance on a stone plaza at dusk, mirrored arm poses, distinct bodies, no merged figures, photorealistic, 24 fps.\n' > "$OUT/prompt_duo.txt"
/usr/bin/time -l "$ROOT/target/release/mmh3" generate --prompt-file "$OUT/prompt_duo.txt" \
  --width 1344 --height 768 --frames 124 --seed 42126 --models "$ROOT/models" \
  --schedule pih3 --steps 2 --attention sol --sparse-start 0 \
  --patch minimax_h3_pih3_2step.safetensors --out "$OUT/duo_pose_pih3_124f.mp4" > "$OUT/duo.log" 2> "$OUT/duo.time"; echo "DUO rc=$? $(date '+%T')" | tee -a "$OUT/phase3.log"
# 4. Batch: 3 sequential 124f piH3 jobs, different seeds/prompts
for i in 1 2 3; do
  printf 'A red fox trotting along a forest trail, photorealistic, golden-hour backlight, seed variant %s, 24 fps motion.\n' "$i" > "$OUT/prompt_batch$i.txt"
  /usr/bin/time -l "$ROOT/target/release/mmh3" generate --prompt-file "$OUT/prompt_batch$i.txt" \
    --width 1344 --height 768 --frames 124 --seed $((42130+i)) --models "$ROOT/models" \
    --schedule pih3 --steps 2 --attention sol --sparse-start 0 \
    --patch minimax_h3_pih3_2step.safetensors --out "$OUT/batch${i}_pih3_124f.mp4" > "$OUT/batch${i}.log" 2> "$OUT/batch${i}.time"
  echo "BATCH$i rc=$? $(date '+%T')" | tee -a "$OUT/phase3.log"
done
echo PHASE3_DONE >> "$OUT/phase3.log"
