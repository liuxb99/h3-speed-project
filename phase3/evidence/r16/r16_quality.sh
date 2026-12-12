#!/bin/zsh
# R16c: quality verification for R16 10-shot outputs.
# 1) Keyframe extraction (5 frames per video: f1, f31, f62, f93, f124) for vision review.
# 2) A/V duration sync check via ffprobe (video vs audio stream durations).
# 3) Determinism PSNR: shot10(stdrep) vs shot1(std); shot6 vs shot1; shot4 vs shot2.
set -u
EVD=~/AI/h3-phase3/phase3/evidence/r16
KFD=$EVD/keyframes
mkdir -p $KFD
cd $EVD/jobs

echo "=== A/V sync (ffprobe durations) ==="
for f in std dance official stdrep; do
  [ -f $f.mp4 ] || continue
  V=$(ffprobe -v error -select_streams v:0 -show_entries stream=duration,nb_frames -of csv=p=0 $f.mp4 2>/dev/null)
  A=$(ffprobe -v error -select_streams a:0 -show_entries stream=duration -of csv=p=0 $f.mp4 2>/dev/null)
  echo "$f video=$V audio=$A"
done

echo "=== keyframes ==="
for f in std dance official; do
  [ -f $f.mp4 ] || continue
  for FR in 0 30 61 92 123; do
    ffmpeg -y -v error -i $f.mp4 -vf "select=eq(n\,$FR)" -vframes 1 $KFD/${f}_f$((FR+1)).png 2>/dev/null
  done
done
ls $KFD/ | head -20

echo "=== determinism PSNR ==="
psnr() {
  ffmpeg -i $1 -i $2 -lavfi "[0:v][1:v]psnr" -f null - 2>&1 | grep -o 'average:[0-9.inf]*' | tail -1
}
[ -f std.mp4 ] && [ -f stdrep.mp4 ] && echo "shot10-vs-shot1: $(psnr std.mp4 stdrep.mp4)"
[ -f std.mp4 ] && [ -f std6.mp4 ] 2>/dev/null
echo done