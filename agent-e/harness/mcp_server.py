#!/usr/bin/env python3
"""h3bench MCP server — expose the benchmark harness as MCP tools over stdio.

Minimal Model Context Protocol server (JSON-RPC 2.0, stdio transport, no deps).
Tools:
  h3bench_health   -> strata/rgov/gpu-lock snapshot
  h3bench_results  -> recent benchmark rows (filters: engine, tier, limit)
  h3bench_qc       -> quality-check an MP4 (video, optional tier/expect-*)
  h3bench_report   -> regenerate COMPARISON.md

Run:  python3 mcp_server.py   (speaks MCP on stdin/stdout)
"""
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

TOOLS = [
    {"name": "h3bench_health",
     "description": "Snapshot: Strata 8080 health, rgov state, gpu.lock owner.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "h3bench_results",
     "description": "Recent benchmark result rows from RESULTS/e.jsonl.",
     "inputSchema": {"type": "object", "properties": {
         "engine": {"type": "string"}, "tier": {"type": "string"},
         "limit": {"type": "integer", "minimum": 1, "maximum": 200}}}},
    {"name": "h3bench_qc",
     "description": "Run qc.py on a produced MP4 (dimensions/frames/audio/full-decode).",
     "inputSchema": {"type": "object", "properties": {
         "video": {"type": "string"}, "tier": {"type": "string",
         "enum": ["T1", "T2", "T3"]},
         "expect_width": {"type": "integer"},
         "expect_height": {"type": "integer"},
         "expect_frames": {"type": "integer"}},
         "required": ["video"]}},
    {"name": "h3bench_report",
     "description": "Regenerate agent-e/COMPARISON.md from all RESULTS/*.jsonl.",
     "inputSchema": {"type": "object", "properties": {}}},
]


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


def tool_health(_args):
    tok = _rgov_token()
    st = _curl_json(STRATA)
    return {"strata": "healthy" if "data" in st else st.get("error"),
            "rgov": _curl_json(f"{RGOV}/state", token=tok) if tok else "no-token",
            "gpu_lock": (LOCK / "owner").read_text().strip()
            if LOCK.is_dir() and (LOCK / "owner").exists()
            else ("held-no-owner" if LOCK.is_dir() else "free")}


def tool_results(args):
    limit = int(args.get("limit", 20))
    engine, tier = args.get("engine"), args.get("tier")
    rows = []
    if E_JSONL.exists():
        for ln in E_JSONL.read_text().splitlines():
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if engine and r.get("engine") != engine:
                continue
            if tier and r.get("tier") != tier:
                continue
            rows.append({k: r.get(k) for k in
                         ("ts", "engine", "tier", "mode", "cold_s", "warm_s",
                          "e2e_s", "verdict", "tag")})
    return {"rows": rows[-limit:]}


def tool_qc(args):
    cmd = [sys.executable, str(HERE / "qc.py"), args["video"]]
    if args.get("tier"):
        cmd += ["--tier", args["tier"]]
    for k, opt in (("expect_width", "--expect-w"),
                   ("expect_height", "--expect-h"),
                   ("expect_frames", "--expect-frames")):
        if args.get(k) is not None:
            cmd += [opt, str(args[k])]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    return {"rc": r.returncode, "stdout": r.stdout[-4000:],
            "stderr": r.stderr[-1500:]}


def tool_report(_args):
    r = subprocess.run([sys.executable, str(HERE / "collect.py")],
                       capture_output=True, text=True, timeout=300)
    return {"rc": r.returncode, "stdout": r.stdout[-2000:],
            "stderr": r.stderr[-1000:]}

DISPATCH = {"h3bench_health": tool_health, "h3bench_results": tool_results,
            "h3bench_qc": tool_qc, "h3bench_report": tool_report}


def reply(mid, result):
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        mid = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params", {})
        try:
            if method == "initialize":
                out = reply(mid, {
                    "protocolVersion": params.get("protocolVersion",
                                                  "2024-11-05"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "h3bench", "version": "1.0.0"}})
            elif method == "tools/list":
                out = reply(mid, {"tools": TOOLS})
            elif method == "tools/call":
                name = params.get("name")
                args = params.get("arguments", {}) or {}
                fn = DISPATCH.get(name)
                if not fn:
                    out = reply(mid, {"isError": True,
                                      "content": [{"type": "text",
                                      "text": f"unknown tool {name}"}]})
                else:
                    try:
                        res = fn(args)
                        out = reply(mid, {"content": [{"type": "text",
                                      "text": json.dumps(res,
                                      ensure_ascii=False, default=str)}]})
                    except Exception as e:
                        out = reply(mid, {"isError": True,
                                          "content": [{"type": "text",
                                          "text": str(e)}]})
            elif method == "ping":
                out = reply(mid, {})
            else:
                out = {"jsonrpc": "2.0", "id": mid,
                       "error": {"code": -32601,
                                 "message": f"method not found: {method}"}}
        except Exception as e:
            out = {"jsonrpc": "2.0", "id": mid,
                   "error": {"code": -32603, "message": str(e)}}
        sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()