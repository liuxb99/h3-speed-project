#!/usr/bin/env python3
"""Agent E quality acceptance (BENCH_SPEC Phase 3).

For a candidate MP4:
  1. ffprobe: video stream width/height/nb_frames, audio stream
     codec_name/sample_rate/channels (target: AAC 32kHz stereo or equivalent)
  2. Extract keyframes (first/mid/last + 2 more) as PNGs for vision QC
  3. Decode check: ffmpeg -v error -i in.mp4 -f null -
  4. Emit a JSON verdict line (append to RESULTS/qc.jsonl):
     {"ts","file","dims_ok","frames_ok","audio_ok","audio_detail",
      "decode_ok","keyframes":[paths],"verdict":"PASS|FAIL","notes"}

Usage:
  python3 qc.py VIDEO.mp4 [--tier T3] [--expect-w 1344 --expect-h 768 --expect-frames 124]
  python3 qc.py --batch DIR_GLOB   # qc every mp4 under RESULTS/videos/*/out.mp4
"""
import argparse, glob, json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.path.expanduser("~/AI/h3-speed-project-20261210"))
RESULTS = ROOT / "RESULTS"
QC_JSONL = RESULTS / "qc.jsonl"

TIER_SPEC = {"T1": (768, 448, 49), "T2": (960, 544, 124), "T3": (1344, 768, 124)}
FRAME_TOL = 8  # temporal VAE grid rounds to multiple-of-8; BENCH_SPEC notes 49->56


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def ffprobe_streams(path):
    r = sh(f"ffprobe -v error -show_streams -of json '{path}'")
    try:
        return json.loads(r.stdout).get("streams", [])
    except Exception:
        return []


def qc_one(path, expect_w=None, expect_h=None, expect_frames=None, tier=None):
    path = Path(path)
    if tier and tier in TIER_SPEC:
        ew, eh, ef = TIER_SPEC[tier]
        expect_w = expect_w or ew
        expect_h = expect_h or eh
        expect_frames = expect_frames or ef
    rec = {"ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
           "file": str(path), "tier": tier, "agent": "e", "notes": ""}
    streams = ffprobe_streams(path)
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)

    # 1. dimensions
    rec["width"] = int(v["width"]) if v else None
    rec["height"] = int(v["height"]) if v else None
    rec["dims_ok"] = bool(v and expect_w and
                         int(v["width"]) == expect_w and int(v["height"]) == expect_h)

    # 2. frame count (nb_frames may be N/A for some containers -> count packets)
    nb = None
    if v and v.get("nb_frames") and v["nb_frames"] != "N/A":
        nb = int(v["nb_frames"])
    if nb is None and v:
        r = sh(f"ffprobe -v error -select_streams v:0 -count_packets "
               f"-show_entries stream=nb_read_packets -of csv=p=0 '{path}'")
        try:
            nb = int(r.stdout.strip())
        except ValueError:
            nb = None
    rec["nb_frames"] = nb
    rec["frames_ok"] = bool(nb and expect_frames and abs(nb - expect_frames) <= FRAME_TOL)

    # 3. audio: AAC 32kHz stereo (or equivalent: >=32kHz, 2ch, lossy/lossless mp4-audio)
    audio_ok = False
    if a:
        codec = a.get("codec_name", "")
        sr = int(a.get("sample_rate", 0) or 0)
        ch = int(a.get("channels", 0) or 0)
        rec["audio_detail"] = {"codec": codec, "sample_rate": sr, "channels": ch}
        audio_ok = codec.lower() in ("aac", "opus", "flac", "pcm_s16le", "alac") \
            and sr >= 32000 and ch == 2
        rec["audio_ok"] = audio_ok
    else:
        rec["audio_detail"] = None
        rec["audio_ok"] = False
        rec["notes"] += " no-audio-stream;"

    # 4. full decode check
    r = sh(f"ffmpeg -v error -i '{path}' -f null - 2>&1")
    rec["decode_ok"] = (r.returncode == 0 and not r.stdout.strip())
    if not rec["decode_ok"]:
        rec["notes"] += f" decode-errors:{r.stdout.strip()[:200]};"

    # 5. keyframes for vision QC
    kf_dir = path.parent / "keyframes"
    kf_dir.mkdir(exist_ok=True)
    dur = 0
    if v:
        r = sh(f"ffprobe -v error -show_entries format=duration -of csv=p=0 '{path}'")
        try:
            dur = float(r.stdout.strip())
        except ValueError:
            dur = 0
    kfs = []
    if dur > 0:
        for i, frac in enumerate((0.02, 0.25, 0.5, 0.75, 0.97)):
            t = max(0.05, dur * frac)
            out = kf_dir / f"kf{i}_{t:.1f}s.png"
            sh(f"ffmpeg -y -v error -ss {t:.2f} -i '{path}' -frames:v 1 '{out}'")
            if out.exists():
                kfs.append(str(out))
    rec["keyframes"] = kfs

    rec["verdict"] = "PASS" if (rec["dims_ok"] and rec["frames_ok"]
                                 and rec["audio_ok"] and rec["decode_ok"]) else "FAIL"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?")
    ap.add_argument("--tier", choices=list(TIER_SPEC))
    ap.add_argument("--expect-w", type=int)
    ap.add_argument("--expect-h", type=int)
    ap.add_argument("--expect-frames", type=int)
    ap.add_argument("--batch", action="store_true",
                    help="QC all RESULTS/videos/*/out.mp4")
    args = ap.parse_args()

    targets = []
    if args.batch:
        targets = sorted(glob.glob(str(RESULTS / "videos" / "*" / "out.mp4")))
    elif args.video:
        targets = [args.video]
    else:
        ap.error("give VIDEO or --batch")

    RESULTS.mkdir(parents=True, exist_ok=True)
    npass = nfail = 0
    for t in targets:
        rec = qc_one(t, args.expect_w, args.expect_h, args.expect_frames, args.tier)
        with open(QC_JSONL, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        npass += rec["verdict"] == "PASS"
        nfail += rec["verdict"] == "FAIL"
        print(f"{rec['verdict']} {t} dims={rec['dims_ok']} frames={rec['frames_ok']} "
              f"audio={rec['audio_ok']} decode={rec['decode_ok']} kfs={len(rec['keyframes'])}")
    print(f"total={len(targets)} pass={npass} fail={nfail}")
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())