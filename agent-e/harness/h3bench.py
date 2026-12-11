#!/usr/bin/env python3
"""h3bench — unified CLI wrapper for the H3 benchmark productization layer.

Subcommands:
  bench    run a benchmark cell via run_bench.py (engine/tier/mode)
  qc       quality-check a produced MP4 via qc.py
  report   regenerate COMPARISON.md via collect.py
  status   show gpu.lock owner, rgov verdict, Strata health, recent results

This wrapper is the single entry point for operators; it never re-implements
engine logic — it delegates to the existing harness scripts.
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.path.expanduser("~/AI/h3-speed-project-20261210"))
RESULTS = ROOT / "RESULTS"
LOCK = RESULTS / "gpu.lock"
E_JSONL = RESULTS / "e.jsonl"
STRATA = "http://localhost:8080/v1/models"
RGOV = "http://localhost:8095"


def _rgov_token():
    try:
        return json.load(open(os.path.expanduser(
            "~/AI/workbench/governor/rgov.json")))["token"]
    except Exception:
        return ""


def _curl_json(url, token=None, timeout=8):
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        return {"error": str(e)}


def cmd_bench(args):
    cmd = [sys.executable, str(HERE / "run_bench.py"),
           "--engine", args.engine, "--tier", args.tier, "--mode", args.mode]
    if args.tag:
        cmd += ["--tag", args.tag]
    if args.notes:
        cmd += ["--notes", args.notes]
    env = dict(os.environ)
    if args.skip_gate:
        env["H3_BENCH_SKIP_GATE"] = "1"
    print("+", " ".join(cmd))
    r = subprocess.run(cmd, env=env)
    return r.returncode


def cmd_qc(args):
    cmd = [sys.executable, str(HERE / "qc.py"), args.video]
    if args.tier:
        cmd += ["--tier", args.tier]
    if args.expect_width:
        cmd += ["--expect-w", str(args.expect_width)]
    if args.expect_height:
        cmd += ["--expect-h", str(args.expect_height)]
    if args.expect_frames:
        cmd += ["--expect-frames", str(args.expect_frames)]
    r = subprocess.run(cmd)
    return r.returncode


def cmd_report(args):
    r = subprocess.run([sys.executable, str(HERE / "collect.py")])
    return r.returncode


def cmd_status(args):
    out = {}
    # gpu lock
    owner_file = LOCK / "owner"
    if LOCK.is_dir() and owner_file.exists():
        out["gpu_lock"] = owner_file.read_text().strip()
    elif LOCK.is_dir():
        out["gpu_lock"] = "held (no owner file)"
    else:
        out["gpu_lock"] = "free"
    # strata
    st = _curl_json(STRATA)
    out["strata"] = "healthy" if "data" in st else st.get("error", "unknown")
    # rgov
    tok = _rgov_token()
    out["rgov"] = _curl_json(f"{RGOV}/state", token=tok) if tok else "no-token"
    # recent results
    recent = []
    if E_JSONL.exists():
        lines = E_JSONL.read_text().splitlines()[-5:]
        for ln in lines:
            try:
                r = json.loads(ln)
                recent.append({k: r.get(k) for k in
                               ("ts", "engine", "tier", "mode", "e2e_s",
                                "verdict", "tag")})
            except Exception:
                pass
    out["recent_results"] = recent
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser(
        prog="h3bench",
        description="Unified H3 benchmark CLI (bench/qc/report/status).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("bench", help="run one benchmark cell")
    p.add_argument("--engine", required=True,
                   choices=["h3-metal", "mmh3", "vpipe", "phosphene"])
    p.add_argument("--tier", required=True, choices=["T1", "T2", "T3"])
    p.add_argument("--mode", default="cold", choices=["cold", "warm"])
    p.add_argument("--tag")
    p.add_argument("--notes", default="")
    p.add_argument("--skip-gate", action="store_true",
                   help="H3_BENCH_SKIP_GATE=1 (DEV-layer measurement)")
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("qc", help="quality-check an MP4")
    p.add_argument("video")
    p.add_argument("--tier", choices=["T1", "T2", "T3"])
    p.add_argument("--expect-width", type=int)
    p.add_argument("--expect-height", type=int)
    p.add_argument("--expect-frames", type=int)
    p.set_defaults(fn=cmd_qc)

    p = sub.add_parser("report", help="regenerate COMPARISON.md")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("status", help="lock/rgov/strata/recent-results snapshot")
    p.set_defaults(fn=cmd_status)

    args = ap.parse_args()
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()