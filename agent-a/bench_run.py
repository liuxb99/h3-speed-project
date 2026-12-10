#!/usr/bin/env python3
"""Agent A bench driver for h3-metal.
Runs T1/T2/T3 scenarios, appends one JSON line per run to RESULTS/a.jsonl.
Usage: python3 bench_run.py <scenario> [...]
Scenarios: t1-official t1-standard t1-fasth3 t2 t3 t1-lightload
Each scenario: gate-admit loop -> gpu.lock -> strata health before/after ->
run h3 (cold+warm in one process where spec says so) -> parse -> append jsonl.
"""
import json, os, re, subprocess, sys, time, datetime

ROOT = os.path.expanduser("~/AI/h3-metal/h3-metal")
MODEL = os.path.expanduser("~/AI/h3-metal/MiniMax-H3")
PROJ = os.path.expanduser("~/AI/h3-speed-project-20261210")
AGENT = f"{PROJ}/agent-a"
RESULTS = f"{PROJ}/RESULTS/a.jsonl"
LOCK = f"{PROJ}/RESULTS/gpu.lock"
RGOV = "http://localhost:8095"
RGOV_TOKEN = json.loads(open("/Users/cyliu99/AI/workbench/governor/rgov.json").read())["token"]
STRATA = "http://localhost:8080/v1/models"
GIT_SHA = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()

FOX = ("A red fox picks its way along a fallen mossy log through a misty forest "
       "at dawn, pauses to sniff the air, then leaps down into the ferns. "
       "Cinematic, shallow depth of field, drifting fog, birdsong.")
STANDARD = ("Nature documentary shot: a red fox trotting along a forest trail in "
            "golden morning light, dappled sunlight through leaves, gentle "
            "handheld camera following the fox, leaves drifting down, ambient "
            "forest sounds, birdsong, cinematic shallow depth of field, 24fps.")

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

def log(msg):
    print(f"[{now()}] {msg}", flush=True)

def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)

def strata_health():
    r = sh(f"curl -s -m5 {STRATA}")
    try:
        d = json.loads(r.stdout)
        return "ok:" + d["data"][0]["id"] + ":" + d["data"][0]["status"]["value"]
    except Exception:
        return "err:" + r.stdout[:80]

def swap_gb():
    r = sh("sysctl -n vm.swapusage")
    m = re.search(r"used = ([\d.]+)M", r.stdout)
    return round(float(m.group(1)) / 1024, 2) if m else None

def mem_gb():
    r = sh("vm_stat")
    pages = {}
    for line in r.stdout.splitlines():
        m = re.match(r"^(Pages free|Pages inactive|Pages speculative|Pages purgeable)\s*:\s*([\d.]+)", line)
        if m:
            pages[m.group(1)] = float(m.group(2).replace(".", ""))
    ps = 16384
    free = sum(pages.values()) * ps / 2**30
    return round(free, 2)

def admit(peak_ram=40, metal=40, tries=12, wait_s=300, budget_s=3600):
    body = json.dumps({"job": "agent-a-h3-bench", "peak_ram_gb": peak_ram,
                       "metal_gb": metal, "disk_write_gb": 5, "class": "heavy",
                       "priority": "high", "checkpoint_support": True})
    t0 = time.time()
    while time.time() - t0 < budget_s:
        r = sh(f"""curl -s -m8 -X POST {RGOV}/admit -H 'authorization: Bearer {RGOV_TOKEN}' \
                  -H 'content-type: application/json' -d '{body}'""")
        try:
            v = json.loads(r.stdout)
        except Exception:
            v = {"verdict": "ERR", "reasons": [r.stdout[:80]]}
        log(f"admit verdict={v.get('verdict')} reasons={v.get('reasons')}")
        if v.get("verdict") in ("GO", "ALLOW"):
            return True, v
        if time.time() - t0 > tries * wait_s:
            return False, v
        time.sleep(wait_s)
    return False, {"verdict": "TIMEOUT"}

def acquire_lock(max_wait_s=3600):
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        r = sh(f"mkdir {LOCK} 2>&1 && echo ACQUIRED || echo BUSY")
        if "ACQUIRED" in r.stdout:
            return True
        log("gpu.lock busy, sleeping 60s")
        time.sleep(60)
    return False

def release_lock():
    sh(f"rmdir {LOCK} 2>/dev/null")

def run_h3(prompts, extra_flags, outdir, env_extra=None, lightload=False):
    """Run h3 interactively with N prompts (cold+warm). Returns (parsed, raw_log)."""
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env["H3_PROFILE"] = "1"
    env["H3_VAE_BF16"] = "1"
    if env_extra:
        env.update(env_extra)
    stdin = "!open off\n!show off\n!output %s\n" % os.path.join(outdir, "output")
    for p in prompts:
        stdin += p + "\n"
    logpath = os.path.join(outdir, "bench.log")
    cmd = (f"/usr/bin/time -l {ROOT}/h3 --profile -d {MODEL} {extra_flags} "
           f"> {logpath} 2>&1 <<< $(cat <<'PROMPTS'\n{stdin}PROMPTS\n)")
    # simpler: write prompts to a file and pipe
    pfile = os.path.join(outdir, "prompts.txt")
    with open(pfile, "w") as f:
        f.write(stdin)
    cmd = f"/usr/bin/time -l {ROOT}/h3 --profile -d {MODEL} {extra_flags} < {pfile} > {logpath} 2>&1"
    t0 = time.time()
    ll_thread = None
    if lightload:
        ll_thread = threading_start_lightload()
    proc = subprocess.run(cmd, shell=True, cwd=ROOT, env=env)
    wall = time.time() - t0
    if ll_thread:
        ll_stop(ll_thread)
    raw = open(logpath, errors="replace").read()
    return parse_log(raw, proc.returncode, wall), raw

import threading
def threading_start_lightload():
    stop = threading.Event()
    def worker():
        body = json.dumps({"model": "qwen4-35b-a3b-abliterated-ud-iq4_xs-mac",
                           "messages": [{"role": "user", "content": "Say OK."}],
                           "max_tokens": 8})
        for i in range(3):
            if stop.is_set():
                return
            sh(f"""curl -s -m60 {STRATA.replace('/models','/chat/completions')} \
                -H 'content-type: application/json' -d '{body}' -o /dev/null""")
            time.sleep(5)
    th = threading.Thread(target=worker, daemon=True)
    th.start()
    return (th, stop)

def ll_stop(pair):
    th, stop = pair
    stop.set()

def parse_log(raw, rc, wall):
    done = re.findall(r"Done -> (\S+) \[([\d.]+)s\]", raw)
    peak = re.search(r"maximum resident set size.*?= (\d+)", raw)
    peak_mb = None
    m2 = re.search(r"([\d.]+)\s*maximum resident set size", raw)
    if m2:
        peak_mb = float(m2.group(1)) / 2**20 * 1024  # bytes->MB approx
    prof = re.findall(r"h3 profile: (.+)", raw)
    return {"rc": rc, "wall_s": round(wall, 2), "done": done,
            "peak_rss_mb": peak_mb, "profile_lines": prof[:40],
            "errors": [l for l in raw.splitlines() if l.startswith("h3: ")][:5]}

def append_jsonl(rec):
    with open(RESULTS, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log(f"appended jsonl: tier={rec.get('tier')} verdict={rec.get('verdict')}")

def base_rec(tier, prompt_kind, seed, cold_s=None, warm_s=None, verdict="PASS", notes=""):
    return {"ts": now(), "agent": "a", "engine": "h3-metal", "git": GIT_SHA,
            "tier": tier, "prompt": prompt_kind, "seed": seed,
            "cold_s": cold_s, "warm_s": warm_s, "load_s": None, "te_s": None,
            "dit_steps": [], "attn_s": None, "vae_s": None, "audio_s": None,
            "encode_s": None, "e2e_s": cold_s, "gpu_util": "UNKNOWN",
            "ram_gb": mem_gb(), "swap_gb": swap_gb(),
            "strata_before": strata_health(), "strata_after": None,
            "verdict": verdict, "notes": notes}

SCENARIOS = {
    "t1-official": dict(tier="T1", prompt="official", seed=0,
        flags="--width 768 --height 448 --frames 49 --steps 20 --seed 0 --layers 45 --reuse 2",
        prompts=[FOX, FOX], out="t1_official"),
    "t1-standard": dict(tier="T1", prompt="standard", seed=42124,
        flags="--width 768 --height 448 --frames 49 --steps 20 --seed 42124 --layers 45 --reuse 2",
        prompts=[STANDARD, STANDARD], out="t1_standard"),
    "t1-fasth3": dict(tier="T1", prompt="standard", seed=42124,
        flags="--width 768 --height 448 --frames 49 --seed 42124 --fasth3",
        prompts=[STANDARD, STANDARD], out="t1_fasth3"),
    "t1-lightload": dict(tier="T1", prompt="standard", seed=42124,
        flags="--width 768 --height 448 --frames 49 --seed 42124 --fasth3",
        prompts=[STANDARD], out="t1_lightload", lightload=True),
    "t1-ssd": dict(tier="T1", prompt="standard", seed=42124,
        flags="--width 768 --height 448 --frames 49 --steps 20 --seed 42124 --layers 45 --reuse 2 --ssd-streaming",
        prompts=[STANDARD, STANDARD], out="t1_ssd"),
    "t2": dict(tier="T2", prompt="standard", seed=42124,
        flags="--width 960 --height 544 --frames 124 --seed 42124 --fasth3",
        prompts=[STANDARD], out="t2"),
    "t3": dict(tier="T3", prompt="standard", seed=42124,
        flags="--width 1344 --height 768 --frames 124 --seed 42124 --fasth3",
        prompts=[STANDARD], out="t3"),
}

def main():
    name = sys.argv[1] if len(sys.argv) > 1 else None
    if name not in SCENARIOS:
        print(f"unknown scenario {name}; have {list(SCENARIOS)}")
        sys.exit(2)
    sc = SCENARIOS[name]
    outdir = f"{AGENT}/runs/{sc['out']}"
    log(f"=== scenario {name} start ===")
    if os.environ.get("H3_BENCH_SKIP_GATE") == "1":
        # Agent B precedent: rgov heavy is structurally DENY (swap hard + disk
        # reserve) with no unlock path short of reboot; run directly and record
        # GATE_BYPASSED honestly instead of queueing forever (user directive #11).
        ok, v = True, {"verdict": "GATE_BYPASSED",
                       "reasons": ["H3_BENCH_SKIP_GATE=1; rgov heavy DENY "
                                   "(swap hard + disk reserve); Agent B precedent"]}
        log("GATE_BYPASSED: skipping rgov admit loop")
    else:
        ok, v = admit()
    if not ok:
        rec = base_rec(sc["tier"], sc["prompt"], sc["seed"],
                       verdict="FAIL", notes=f"gate: {v.get('verdict')} {v.get('reasons')} BLOCKED_GATE")
        append_jsonl(rec)
        log(f"BLOCKED_GATE for {name}: {v}")
        sys.exit(3)
    if not acquire_lock():
        rec = base_rec(sc["tier"], sc["prompt"], sc["seed"],
                       verdict="FAIL", notes="gpu.lock timeout")
        append_jsonl(rec)
        sys.exit(4)
    try:
        sb = strata_health()
        parsed, raw = run_h3(sc["prompts"], sc["flags"], outdir,
                             lightload=sc.get("lightload", False))
        sa = strata_health()
        done = parsed["done"]
        cold_s = float(done[0][1]) if len(done) >= 1 else None
        warm_s = float(done[1][1]) if len(done) >= 2 else None
        rec = base_rec(sc["tier"], sc["prompt"], sc["seed"],
                       cold_s=cold_s, warm_s=warm_s,
                       verdict="PASS" if parsed["rc"] == 0 and done else "FAIL",
                       notes=f"rc={parsed['rc']} peak_rss_mb={parsed['peak_rss_mb']} "
                             f"lightload={sc.get('lightload', False)} "
                             f"profile={parsed['profile_lines'][:6]} "
                             f"errors={parsed['errors']}")
        rec["strata_before"] = sb
        rec["strata_after"] = sa
        rec["e2e_s"] = cold_s
        append_jsonl(rec)
        log(f"=== scenario {name} done: cold={cold_s} warm={warm_s} rc={parsed['rc']} ===")
    finally:
        release_lock()

if __name__ == "__main__":
    main()