#!/usr/bin/env python3
"""Autonomous research cycle — WorkGraph driven.

Reads research/workgraph.json, checks real state (git, artifacts, processes),
picks the next pending/running todo, executes it (generation via
mmh3_unified.py), updates the todo, appends evidence, and emits a JSON
snapshot for the 11-section research-reflection report.

Usage: python3 research/autonomous_cycle.py [--task-id ID] [--dry-run]
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WG = ROOT / "research" / "workgraph.json"
UNIFIED = Path.home() / "AI/h3-metal/AI-Movies-go/recipes/mmh3/unified/mmh3_unified.py"
MMH3 = ROOT / "agent-b/mmh3-src/target/release/mmh3"
PHASE3_MMH3 = Path.home() / "AI/h3-phase3/agent-b/mmh3-src/target/release/mmh3"
QC_DIR = Path.home() / "Library/Mac-H3-Streaming-QC"


def load():
    return json.loads(WG.read_text())


def save(wg):
    wg["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S+08:00")
    WG.write_text(json.dumps(wg, ensure_ascii=False, indent=1))


def git_log(repo, n=3):
    try:
        return subprocess.run(["git", "-C", str(repo), "log", "--oneline", f"-{n}"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:
        return f"(git error: {e})"


def snapshot(wg):
    snap = {
        "workgraph_updated": wg.get("updated"),
        "master_goal": wg["master_goal"]["text"],
        "stage_goal": wg["stage_goal"]["text"],
        "todos": {t["id"]: t["status"] for t in wg["todos"]},
        "pending": [t["id"] for t in wg["todos"] if t["status"] == "pending"],
        "running": [t["id"] for t in wg["todos"] if t["status"] == "running"],
        "blocked": [t["id"] for t in wg["todos"] if t["status"] == "blocked"],
        "git": {
            "h3-speed": git_log(ROOT),
            "AI-Movies-go": git_log(Path.home() / "AI/h3-metal/AI-Movies-go"),
            "phase3": git_log(Path.home() / "AI/h3-phase3"),
        },
        "artifacts": {p.name: p.stat().st_size for p in sorted(QC_DIR.glob("*_stream.mp4"))} if QC_DIR.exists() else {},
        "mmh3_binary": str(MMH3) if MMH3.exists() else (str(PHASE3_MMH3) if PHASE3_MMH3.exists() else None),
        "mmh3_running": subprocess.run(["pgrep", "-x", "mmh3"], capture_output=True, text=True).stdout.strip() != "",
    }
    return snap


def run_cmd(argv, env=None, timeout=600):
    e = dict(os.environ)
    if env:
        e.update(env)
    r = subprocess.run(argv, env=e, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr)[-2000:]


def execute_task(wg, task):
    """Execute one todo. Returns (status, evidence)."""
    tid = task["id"]
    if tid == "UN-02":
        out = QC_DIR / "09_unified_still.png"
        rc, log = run_cmd([sys.executable, str(UNIFIED), "t2i",
                           "--prompt", "a blue glazed ceramic cup on a wooden table by window light, photorealistic",
                           "--seed", "1", "--out", str(out)])
        return ("done" if rc == 0 and out.exists() else "blocked",
                f"t2i via mmh3_unified rc={rc} out={out} bytes={out.stat().st_size if out.exists() else 0}")
    if tid == "PO-01":
        bin_ = PHASE3_MMH3 if PHASE3_MMH3.exists() else MMH3
        out = QC_DIR / "06_pose_solo_smoke.mp4"
        env = {"MMH3_METAL_POSE_RESEARCH": "1", "MMH3_METAL_BOUNDED_TE": "1",
               "MMH3_METAL_TRIM_PHASES": "1", "MMH3_POOL_LIMIT_GB": "1"}
        rc, log = run_cmd([str(bin_), "generate",
                           "--prompt", "a woman dancing gracefully in a hanfu costume, cinematic",
                           "--width", "1344", "--height", "768", "--frames", "124",
                           "--seed", "73003", "--models", str(bin_.parent / "models"),
                           "--attention", "dense", "--steps", "2", "--schedule", "pih3",
                           "--patch", str(bin_.parent / "models/patches/minimax_h3_pih3_2step.safetensors"),
                           "--vram-budget", "2.6",
                           "--pose-control", str(Path.home() / "AI/r81-native-metal-20261220/r77-smoke-prepare/R77-pose-source.mp4"),
                           "--pose-controlnet", str(Path.home() / "AI/r81-native-metal-20261220/union2-import/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors"),
                           "--pose-rgb-budget-mib", "1664", "--pose-block-budget-mib", "1536",
                           "--out", str(out)], env=env, timeout=600)
        return ("done" if rc == 0 and out.exists() else "blocked",
                f"pose budget 2.6 rc={rc} out={out} bytes={out.stat().st_size if out.exists() else 0}")
    return ("blocked", f"no executor for {tid} — needs agent decision")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    wg = load()
    snap = snapshot(wg)
    if args.dry_run:
        print(json.dumps(snap, ensure_ascii=False, indent=1))
        return
    task = next((t for t in wg["todos"] if t["id"] == args.task_id), None) \
        or next((t for t in wg["todos"] if t["status"] in ("running", "pending")), None)
    if not task:
        print(json.dumps({"status": "idle", "snapshot": snap}, ensure_ascii=False, indent=1))
        return
    if task["status"] == "pending":
        task["status"] = "running"
    status, evidence = execute_task(wg, task)
    task["status"] = status
    task["evidence"] = evidence
    task["last_run"] = time.strftime("%Y-%m-%dT%H:%M:%S+08:00")
    save(wg)
    print(json.dumps({"task": task["id"], "status": status, "evidence": evidence,
                      "snapshot": snapshot(load())}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
