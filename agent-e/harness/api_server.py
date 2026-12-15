#!/usr/bin/env python3
"""h3bench HTTP API wrapper — thin JSON layer over the benchmark harness.

Endpoints (stdlib http.server, no deps):
  GET  /health                -> {ok, strata, rgov, gpu_lock}
  GET  /results?engine=&tier=&limit=  -> recent e.jsonl rows (filtered)
  POST /bench  {engine, tier, mode, tag?, skip_gate?}
        -> queues a bench cell (subprocess), returns {pid, tag, log}
  GET  /bench/<tag>/status    -> tail of that cell's log + verdict if done
  POST /qc {video, tier?, expect_width?, expect_height?, expect_frames?}
        -> runs qc.py synchronously, returns its JSON verdict

Run:  python3 api_server.py [--port 8420]
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

HERE = Path(__file__).resolve().parent
ROOT = Path(os.path.expanduser("~/AI/h3-speed-project-20261210"))
RESULTS = ROOT / "RESULTS"
LOCK = RESULTS / "gpu.lock"
E_JSONL = RESULTS / "e.jsonl"
STRATA = "http://localhost:8080/v1/models"
RGOV = "http://localhost:8095"
LOG_DIR = HERE / "api_logs"
LOG_DIR.mkdir(exist_ok=True)

_running = {}  # tag -> {pid, log, started}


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


def _health():
    tok = _rgov_token()
    st = _curl_json(STRATA)
    return {
        "ok": True,
        "strata": "healthy" if "data" in st else st.get("error", "unknown"),
        "rgov": _curl_json(f"{RGOV}/state", token=tok) if tok else "no-token",
        "gpu_lock": (LOCK / "owner").read_text().strip()
        if LOCK.is_dir() and (LOCK / "owner").exists()
        else ("held-no-owner" if LOCK.is_dir() else "free"),
    }


def _results(qs):
    limit = int(qs.get("limit", ["20"])[0])
    engine = qs.get("engine", [None])[0]
    tier = qs.get("tier", [None])[0]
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
            rows.append(r)
    return rows[-limit:]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        if u.path == "/health":
            return self._send(200, _health())
        if u.path == "/results":
            return self._send(200, {"rows": _results(qs)})
        if u.path.startswith("/bench/") and u.path.endswith("/status"):
            tag = u.path.split("/")[2]
            info = _running.get(tag)
            log_path = LOG_DIR / f"{tag}.log"
            tail = ""
            if log_path.exists():
                tail = "\n".join(log_path.read_text().splitlines()[-15:])
            verdict = None
            if E_JSONL.exists():
                for ln in E_JSONL.read_text().splitlines():
                    try:
                        r = json.loads(ln)
                        if r.get("tag") == tag:
                            verdict = r.get("verdict")
                    except Exception:
                        pass
            return self._send(200, {"tag": tag, "running": bool(
                info and info.get("pid")), "verdict": verdict,
                "log_tail": tail})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            body = {}
        if u.path == "/bench":
            engine = body.get("engine")
            tier = body.get("tier")
            mode = body.get("mode", "cold")
            if engine not in ("h3-metal", "mmh3", "vpipe", "phosphene") \
                    or tier not in ("T1", "T2", "T3"):
                return self._send(400, {"error": "bad engine/tier"})
            tag = body.get("tag") or f"api_{engine}_{tier}_{mode}_{int(__import__('time').time())}"
            cmd = [sys.executable, str(HERE / "run_bench.py"),
                   "--engine", engine, "--tier", tier, "--mode", mode,
                   "--tag", tag]
            if body.get("notes"):
                cmd += ["--notes", str(body["notes"])]
            env = dict(os.environ)
            if body.get("skip_gate"):
                env["H3_BENCH_SKIP_GATE"] = "1"
            logf = open(LOG_DIR / f"{tag}.log", "w")
            p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                 env=env, start_new_session=True)
            _running[tag] = {"pid": p.pid, "log": str(logf.name),
                             "started": __import__("time").time()}
            return self._send(202, {"tag": tag, "pid": p.pid,
                                    "log": str(logf.name)})
        if u.path == "/qc":
            video = body.get("video")
            if not video:
                return self._send(400, {"error": "video required"})
            cmd = [sys.executable, str(HERE / "qc.py"), video]
            for k, opt in (("tier", "--tier"), ("expect_width", "--expect-w"),
                           ("expect_height", "--expect-h"),
                           ("expect_frames", "--expect-frames")):
                if body.get(k) is not None:
                    cmd += [opt, str(body[k])]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            return self._send(200, {"rc": r.returncode,
                                    "stdout": r.stdout[-4000:],
                                    "stderr": r.stderr[-2000:]})
        return self._send(404, {"error": "not found"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8420)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"h3bench api on {args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()