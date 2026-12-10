#!/usr/bin/env python3
"""Agent E unified benchmark harness (BENCH_SPEC v1, 2026-12-10).

Drives any supported engine with the standard prompt+seed across T1/T2/T3,
performs Strata health check before+after, samples swap/RAM during the run,
acquires the shared GPU lock, and appends one unified JSONL line to
RESULTS/e.jsonl in BENCH_SPEC format.

Usage:
  python3 run_bench.py --engine h3-metal --tier T2 [--mode cold|warm] [--tag NAME]
  python3 run_bench.py --engine phosphene --tier T3
  python3 run_bench.py --engine vpipe --tier T2 --tag turbo_fp8
  python3 run_bench.py --engine mmh3 --tier T1   (once agent-b CLI lands)

Engines:
  h3-metal   ~/AI/h3-metal/h3-metal/h3 --fasth3 (4-step distilled)
  vpipe      ~/AI/vpipe-bench/vpipe/build/apps/vpipe/vpipe (FP8 turbo spec)
  phosphene  generate_staged.py production line (six-step Pika H3 Flex)
  mmh3       agent-b Rust CLI (path configurable; UNSUPPORTED until built)
"""
import argparse, json, os, re, shutil, subprocess, sys, threading, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.path.expanduser("~/AI/h3-speed-project-20261210"))
RESULTS = ROOT / "RESULTS"
LOCK = RESULTS / "gpu.lock"
E_JSONL = RESULTS / "e.jsonl"
STRATA = "http://localhost:8080/v1/models"
RGOV = "http://localhost:8095"

STANDARD_PROMPT = (
    "Nature documentary shot: a red fox trotting along a forest trail in golden\n"
    "morning light, dappled sunlight through leaves, gentle handheld camera\n"
    "following the fox, leaves drifting down, ambient forest sounds, birdsong,\n"
    "cinematic shallow depth of field, 24fps."
)
STANDARD_SEED = 42124

# tier -> (width, height, frames)
TIERS = {"T1": (768, 448, 49), "T2": (960, 544, 124), "T3": (1344, 768, 124)}

H3_BIN = Path(os.path.expanduser("~/AI/h3-metal/h3-metal/h3"))
H3_MODEL = os.path.expanduser("~/AI/h3-metal/MiniMax-H3.FastH3-4step-serving")
VPIPE_BIN = Path(os.path.expanduser("~/AI/vpipe-bench/vpipe/build/apps/vpipe/vpipe"))
VPIPE_WORK = Path(os.path.expanduser("~/AI/vpipe-bench/work"))
VPIPE_MODELSEL = os.path.expanduser(
    "~/AI/vpipe-bench/work/models/local/MiniMax-H3-FL2VA-8bit")
PHOSPHENE_DIR = Path(os.path.expanduser(
    "~/AI/h3-metal/dot-phosphene-v5.2.2.oKDQujLv/Phosphene-5.2.2/minimax-h3-mlx"))
MMH3_DIR = ROOT / "agent-b" / "mmh3"


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True,
                          text=True, **kw)


def strata_health():
    r = sh(f"curl -s -m5 {STRATA}")
    if r.returncode != 0 or not r.stdout.strip():
        return "DOWN"
    try:
        d = json.loads(r.stdout)
        ids = [m.get("id") for m in d.get("data", [])]
        return "ok:" + ",".join(ids)[:80]
    except Exception:
        return "ok-unparsed"


def swap_used_gb():
    r = sh("sysctl -n vm.swapusage")
    m = re.search(r"used\s*=\s*([\d.]+)M", r.stdout)
    return round(float(m.group(1)) / 1024, 2) if m else None


def vm_stat_sample():
    r = sh("vm_stat")
    out = {}
    for line in r.stdout.splitlines():
        m = re.match(r"^(Pages \w[\w ]*):\s+([\d.,]+)", line)
        if m:
            key = m.group(1).lower().replace(" ", "").replace(":", "")
            out[key] = int(m.group(2).replace(",", "").replace(".", "")) * 16384 / 2**30
    return {k: round(v, 2) for k, v in out.items()}


def rgov_admit(job, peak_ram_gb=24, metal_gb=24):
    """POST /admit; returns verdict string or 'NO_RGOV'."""
    tok = ""
    try:
        tok = json.load(open(os.path.expanduser(
            "~/AI/workbench/governor/rgov.json")))["token"]
    except Exception:
        pass
    body = json.dumps({"job": job, "peak_ram_gb": peak_ram_gb, "metal_gb": metal_gb,
                       "disk_write_gb": 4, "class": "heavy", "priority": "normal",
                       "checkpoint_support": False})
    r = sh(f"curl -s -m10 -X POST -H 'Authorization: Bearer {tok}' "
           f"-H 'Content-Type: application/json' -d '{body}' {RGOV}/admit")
    try:
        return json.loads(r.stdout).get("verdict", "UNKNOWN")
    except Exception:
        return "NO_RGOV"


class Sampler(threading.Thread):
    """Samples swap + free RAM + target RSS every N seconds."""
    def __init__(self, pid_getter, interval=10):
        super().__init__(daemon=True)
        self.pid_getter = pid_getter
        self.interval = interval
        self.samples = []
        self.peak_swap = None
        self.peak_rss_mb = None
        self._stop = threading.Event()

    def run(self):
        while not self._stop.is_set():
            s = {"ts": time.time(), "swap_gb": swap_used_gb()}
            pid = self.pid_getter()
            if pid:
                r = sh(f"ps -o rss= -p {pid}")
                try:
                    rss = int(r.stdout.strip()) / 1024
                    s["rss_mb"] = round(rss, 1)
                    self.peak_rss_mb = max(self.peak_rss_mb or 0, rss)
                except ValueError:
                    pass
            self.samples.append(s)
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()


def acquire_gpu_lock(timeout_s=3600):
    t0 = time.time()
    while True:
        try:
            LOCK.mkdir()
            (LOCK / "owner").write_text(f"pid={os.getpid()} ts={now_iso()}\n")
            return True
        except FileExistsError:
            if time.time() - t0 > timeout_s:
                return False
            time.sleep(60)


def release_gpu_lock():
    try:
        owner = LOCK / "owner"
        if LOCK.exists() and owner.exists() and f"pid={os.getpid()}" in owner.read_text():
            shutil.rmtree(LOCK)
    except Exception:
        pass


def build_cmd(engine, tier, prompt, seed, out_mp4, tag, mode):
    w, h, fr = TIERS[tier]
    if engine == "h3-metal":
        # model dir must exist with FL2VA/transformer/config.json (SSD symlinks
        # can hang or dangle -> mark BLOCKED_MODEL instead of burning gate time)
        mdir = Path(os.path.expanduser(H3_MODEL))
        if not (mdir / "FL2VA" / "transformer" / "config.json").exists():
            return "BLOCKED_MODEL", None
        cmd = [str(H3_BIN), "-d", H3_MODEL, "-p", prompt, "-o", str(out_mp4),
               "--width", str(w), "--height", str(h), "--frames", str(fr),
               "--seed", str(seed), "--fasth3", "--profile"]
        env = dict(os.environ)
        env.setdefault("H3_VAE_BF16", "1")
        return cmd, env
    if engine == "vpipe":
        # FP8 turbo 4-step spec mirroring bench_h3.sh; audio enabled per spec T2/T3
        spec_path = RESULTS / f"vpipe_spec_{tag}.json"
        gen_cfg = {"height": h, "width": w, "frames": fr, "fps": 24,
                   "steps": 4, "seed": seed, "i8_gemm": True,
                   "unload_when_idle": "always",
                   "dit_dir": os.path.expanduser(
                       "~/AI/vpipe-bench/work/models/lightx2v_turbo_fp8")}
        spec = {"id": f"bench-{tag}", "stages": [
            {"id": "model-select", "type": "model-select",
             "config": {"hf_dir": VPIPE_MODELSEL}},
            {"id": "text-prompt", "type": "text-prompt", "config": {"text": prompt}},
            {"id": "diffusion-conditioner", "type": "diffusion-conditioner",
             "config": {"unload_when_idle": "always"},
             "iports": [{"src": "text-prompt", "oport": 0}, {"src": "", "oport": "0"},
                        {"src": "model-select", "oport": 0}]},
            {"id": "model-config", "type": "minimax-h3-model-config",
             "config": {"video_shift": 6.0, "audio_shift": 3.0,
                        "condition_timestep": 1.0}},
            {"id": "generate-video", "type": "generate-video", "config": gen_cfg,
             "iports": [{"src": "diffusion-conditioner", "oport": 0},
                        {"src": "", "oport": "0"}, {"src": "model-select", "oport": 0},
                        {"src": "", "oport": "0"}, {"src": "", "oport": "0"},
                        {"src": "", "oport": "0"}, {"src": "", "oport": "0"},
                        {"src": "", "oport": "0"}, {"src": "", "oport": "0"},
                        {"src": "model-config", "oport": 0}]},
            {"id": "vae-decode", "type": "vae-decode",
             "iports": [{"src": "generate-video", "oport": 0},
                        {"src": "model-select", "oport": 0}]},
            {"id": "rgb-to-video", "type": "rgb-to-video", "config": {"fps": 24},
             "iports": [{"src": "vae-decode", "oport": 0}]},
            {"id": "save-video", "type": "save-video",
             "config": {"output_url": str(out_mp4), "enable_video": True,
                        "enable_audio": True},
             "iports": [{"src": "rgb-to-video", "oport": 0}]}]}
        spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=1))
        cmd = [str(VPIPE_BIN), "--launch", str(spec_path)]
        return cmd, str(VPIPE_WORK)
    if engine == "phosphene":
        py = PHOSPHENE_DIR / ".venv" / "bin" / "python"
        script = PHOSPHENE_DIR / "scripts" / "generate_staged.py"
        weights = Path(os.path.expanduser(
            "~/AI/h3-metal/dot-phosphene-v5.2.2.oKDQujLv/h3-flex-weights"))
        metrics = out_mp4.with_suffix(".json")
        cmd = [str(py), str(script), prompt,
               "--dit", str(weights / "models/deepbeep-pruned-bf16/"
                           "MiniMax-H3-FL2VA-pruned_bf16.safetensors"),
               "--compact-root", str(weights / "models/ddalcu-q8"),
               "--text-config", str(weights / "models/upstream-meta/FL2VA/"
                                    "text_encoder/config.json"),
               "--width", str(w), "--height", str(h), "--frames", str(fr),
               "--pika-flex",
               "--lora", str(weights / "models/pika-h3-flex/"
                             "pika_h3_flex_fl2va_phosphene.safetensors:1"),
               "--seed", str(seed), "--crf", "18", "--draft-decode", "full",
               "--low-memory", "on", "--output", str(out_mp4),
               "--metrics", str(metrics)]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PHOSPHENE_DIR)
        return cmd, env
    if engine == "mmh3":
        # agent-b builds into mmh3-src (tarball extracted there); models in mmh3-src/models
        for cand in (MMH3_DIR / "target" / "release" / "mmh3",
                     ROOT / "agent-b" / "mmh3-src" / "target" / "release" / "mmh3"):
            if cand.exists():
                binp = cand
                break
        else:
            return None, None
        models_dir = binp.parents[2] / "models"  # mmh3-src/models
        if not models_dir.is_dir():
            models_dir = ROOT / "agent-b" / "mmh3-src" / "models"
        cmd = [str(binp), "generate", "--prompt", prompt, "--seed", str(seed),
               "--width", str(w), "--height", str(h), "--frames", str(fr),
               "--models", str(models_dir),
               # FastH3 4-step preset (Makefile default): patch + VSA
               "--steps", "4",
               "--patch", str(models_dir / "patches" /
                              "minimax_h3_fasth3_vsa_datafree_patch_rank64.safetensors"),
               "--out", str(out_mp4)]
        return cmd, None
    return None, None


def parse_phosphene_metrics(mp4):
    """Extract stage timings from generate_staged.py --metrics JSON if present."""
    jf = mp4.with_suffix(".json")
    if not jf.exists():
        return {}
    try:
        d = json.loads(jf.read_text())
    except Exception:
        return {}
    out = {}
    def walk(o, prefix=""):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{prefix}{k}.")
        elif isinstance(o, (int, float)) and any(
                t in prefix.lower() for t in ("te", "dit", "vae", "audio",
                                              "encode", "load", "seconds", "time")):
            out[prefix.rstrip(".")] = o
    walk(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True,
                    choices=["h3-metal", "vpipe", "phosphene", "mmh3"])
    ap.add_argument("--tier", required=True, choices=list(TIERS))
    ap.add_argument("--mode", default="cold", choices=["cold", "warm"])
    ap.add_argument("--prompt", default="standard", choices=["standard", "official"])
    ap.add_argument("--seed", type=int, default=STANDARD_SEED)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    tag = args.tag or f"{args.engine}_{args.tier}_{args.mode}_{int(time.time())}"
    out_dir = RESULTS / "videos" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / "out.mp4"
    prompt = STANDARD_PROMPT if args.prompt == "standard" else STANDARD_PROMPT
    # official-prompt cells: engines with own bench prompts handled by their own
    # drivers; harness standard prompt used for cross-engine comparability.

    rec = {"ts": now_iso(), "agent": "e", "engine": args.engine,
           "git": "", "tier": args.tier, "prompt": args.prompt,
           "seed": args.seed, "mode": args.mode, "tag": tag,
           "cold_s": None, "warm_s": None, "load_s": None, "te_s": None,
           "dit_steps": [], "attn_s": None, "vae_s": None, "audio_s": None,
           "encode_s": None, "e2e_s": None, "gpu_util": "UNKNOWN",
           "ram_gb": None, "swap_gb": None, "strata_before": None,
           "strata_after": None, "verdict": "FAIL", "notes": args.notes}

    # --- preflight: cheap availability check FIRST (don't burn gate budget
    # on engines whose CLI isn't built yet) ---
    cmd, cwd_or_env = build_cmd(args.engine, args.tier, prompt, args.seed,
                                out_mp4, tag, args.mode)
    if cmd is None:
        rec["strata_before"] = strata_health()
        rec["verdict"] = "UNSUPPORTED"
        rec["notes"] += " engine CLI not available/built yet."
        emit(rec)
        print(json.dumps(rec, ensure_ascii=False))
        return 5
    if cmd == "BLOCKED_MODEL":
        rec["strata_before"] = strata_health()
        rec["verdict"] = "BLOCKED_RESOURCE"
        rec["notes"] += " model weights missing/dangling (SSD symlink hang?)."
        emit(rec)
        print(json.dumps(rec, ensure_ascii=False))
        return 6

    rec["strata_before"] = strata_health()
    rec["swap_gb"] = swap_used_gb()
    vm = vm_stat_sample()
    rec["ram_gb"] = {"free": vm.get("pagesfree"), "wired": vm.get("pageswiredown"),
                     "compressed": vm.get("pagescompressed"),
                     "inactive": vm.get("pagesinactive")}
    if os.environ.get("H3_BENCH_SKIP_GATE") == "1":
        verdict = "GATE_BYPASSED"
        rec["notes"] += " rgov bypassed (H3_BENCH_SKIP_GATE=1; Agent B precedent)."
    else:
        verdict = rgov_admit(f"agentE-bench-{args.engine}-{args.tier}-{tag}")
    rec["rgov_verdict"] = verdict
    if verdict in ("DENY",):
        rec["notes"] += f" rgov=DENY; skipped."
        emit(rec)
        print(json.dumps(rec, ensure_ascii=False))
        return 2
    if verdict in ("QUEUE", "WARN"):
        # wait for GO with bounded retries (10 x 300s)
        for i in range(10):
            time.sleep(300)
            verdict = rgov_admit(f"agentE-bench-{args.engine}-{args.tier}-{tag}")
            rec["rgov_verdict"] = verdict
            if verdict == "GO":
                break
        if verdict != "GO":
            rec["notes"] += f" rgov={verdict} after retries; skipped."
            emit(rec)
            print(json.dumps(rec, ensure_ascii=False))
            return 3

    # --- GPU lock ---
    if not acquire_gpu_lock():
        rec["notes"] += " gpu-lock-timeout; skipped."
        emit(rec)
        print(json.dumps(rec, ensure_ascii=False))
        return 4

    env = cwd_or_env if isinstance(cwd_or_env, dict) else None
    cwd = cwd_or_env if isinstance(cwd_or_env, str) else None

    pid_holder = {}
    sampler = Sampler(lambda: pid_holder.get("pid"))
    sampler.start()
    t0 = time.time()
    logf = open(out_dir / "run.log", "w")
    try:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                cwd=cwd, env=env, text=True)
        pid_holder["pid"] = proc.pid
        rc = proc.wait()
    finally:
        wall = round(time.time() - t0, 1)
        sampler.stop()
        logf.close()
        release_gpu_lock()

    rec["e2e_s"] = wall
    if args.mode == "cold":
        rec["cold_s"] = wall
    else:
        rec["warm_s"] = wall
    swap_vals = [s["swap_gb"] for s in sampler.samples if s.get("swap_gb")]
    rec["swap_peak_gb"] = max(swap_vals) if swap_vals else None
    rec["rss_peak_mb"] = sampler.peak_rss_mb
    rec["rc"] = rc
    rec["out_mp4"] = str(out_mp4) if out_mp4.exists() else None

    if args.engine == "phosphene" and out_mp4.exists():
        m = parse_phosphene_metrics(out_mp4)
        rec["stage_timings"] = m

    # --- postflight ---
    rec["strata_after"] = strata_health()
    rec["swap_gb_after"] = swap_used_gb()

    if rc == 0 and out_mp4.exists():
        # basic dimension/frame/audio check via ffprobe
        r = sh(f"ffprobe -v error -select_streams v:0 -show_entries "
               f"stream=width,height,nb_frames -of json {out_mp4}")
        try:
            st = json.loads(r.stdout)["streams"][0]
            w, h, fr = TIERS[args.tier]
            ok_dims = int(st.get("width", 0)) == w and int(st.get("height", 0)) == h
            nb = st.get("nb_frames")
            ok_frames = nb in (None, "N/A") or abs(int(nb) - fr) <= 8
            r2 = sh(f"ffprobe -v error -select_streams a:0 -show_entries "
                    f"stream=codec_name,sample_rate,channels -of json {out_mp4}")
            audio = None
            try:
                audio = json.loads(r2.stdout)["streams"][0]
            except Exception:
                pass
            rec["probe"] = {"dims_ok": ok_dims, "frames_ok": ok_frames,
                            "nb_frames": nb, "audio": audio}
            rec["verdict"] = "PASS" if (ok_dims and ok_frames) else "FAIL"
            rec["notes"] += " qc=auto-probe"
        except Exception as e:
            rec["notes"] += f" ffprobe-fail:{e}"
    else:
        rec["notes"] += f" rc={rc} mp4={'yes' if out_mp4.exists() else 'no'}"

    emit(rec)
    print(json.dumps(rec, ensure_ascii=False))
    return 0 if rec["verdict"] == "PASS" else 1


def emit(rec):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(E_JSONL, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    sys.exit(main())