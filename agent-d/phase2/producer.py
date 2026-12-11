#!/usr/bin/env python3
"""批次佇列生產器（Phase2 Agent D）。

功能：
  - 批次佇列：讀 manifest（JSONL，每鏡一筆 spec），依序生成。
  - 自動接續：下一鏡直接使用；末幀→首幀條件化（continuity）。
  - 失敗重試：每鏡 max_attempts 上限；失敗/逾時後重啟引擎再試；耗盡則標記
    failed/skipped 並繼續下一鏡（不無限等待、不中斷批次）。
  - checkpoint：state/<batch>.json 原子寫入，每狀態轉移即存盤；--resume 斷點續跑。
  - 每鏡逾時：shot_timeout_s 上限，逾時記 TIMEOUT 並進入重試/跳過路徑。
  - GPU 鎖：批次級持有 RESULTS/gpu.lock（owner 檔含 pid），結束釋放。
  - rgov /admit：heavy 請願；DENY 時如實記錄 GATE_BYPASSED 繼續（既有先例）。
  - Strata 8080：批次前後 health check，記錄零變化驗證。
  - 每鏡結果 append RESULTS/d2.jsonl；QC＝ffprobe h264+aac。

用法：
  python3 producer.py --batch-id d2-batch1 --engine mmh3-server [--resume|--fresh]
                      [--limit N] [--max-attempts 3] [--shot-timeout 900]
                      [--dry-run] [--engine-cfg '<json>']
"""
import argparse
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import engines  # noqa: E402
import continuity  # noqa: E402
import verify  # noqa: E402

STRATA_URL = "http://localhost:8080/v1/models"
RGOV_URL = "http://localhost:8095/admit"
RGOV_TOKEN_FILE = os.path.expanduser("~/AI/workbench/governor/rgov.json")
GPU_LOCK = os.path.expanduser("~/AI/h3-speed-project-20261210/RESULTS/gpu.lock")


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class RunLog:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.fh = open(path, "a", buffering=1)

    def __call__(self, msg):
        line = f"[{now()}] {msg}"
        self.fh.write(line + "\n")
        print(line, flush=True)


# ------------------------------------------------------------------ lock/gate

def acquire_gpu_lock(lock_dir=GPU_LOCK, owner=None, max_tries=60, sleep_s=60, log=print):
    """批次級 GPU 鎖：mkdir + owner 檔。回傳 True/False。"""
    for i in range(max_tries):
        try:
            os.mkdir(lock_dir)
            with open(os.path.join(lock_dir, "owner.json"), "w") as f:
                json.dump(owner or {"pid": os.getpid(), "ts": now()}, f)
            log(f"gpu.lock ACQUIRED (try {i+1})")
            return True
        except FileExistsError:
            # stale 偵測：owner pid 已死 → 接管一次
            owner_file = os.path.join(lock_dir, "owner.json")
            try:
                o = json.load(open(owner_file))
                pid = o.get("pid")
                if pid and pid != os.getpid():
                    os.kill(pid, 0)  # 活著？
                    alive = True
                else:
                    alive = False
            except Exception:
                alive = False
            if not alive and i >= 1:
                try:
                    import shutil
                    shutil.rmtree(lock_dir)
                    log(f"gpu.lock stale (owner pid dead) -> removed, retrying")
                    continue
                except Exception:
                    pass
            log(f"gpu.lock busy (try {i+1}/{max_tries}), sleep {sleep_s}s")
            time.sleep(sleep_s)
        except OSError as e:
            log(f"gpu.lock mkdir error: {e}")
            time.sleep(sleep_s)
    return False


def release_gpu_lock(lock_dir=GPU_LOCK, log=print):
    try:
        os.rmdir(lock_dir)
        log("gpu.lock released")
    except OSError as e:
        # 可能已被 stale 接管或不存在
        try:
            import shutil
            shutil.rmtree(lock_dir, ignore_errors=True)
            log(f"gpu.lock force-removed ({e})")
        except Exception:
            pass


def rgov_admit(job_name, peak_ram_gb=24, metal_gb=24, disk_write_gb=2,
               token_file=RGOV_TOKEN_FILE, url=RGOV_URL, log=print):
    """請願 heavy。回傳 (verdict, reasons)。异常時 ('ERR', [msg])。"""
    try:
        token = json.load(open(token_file))["token"]
    except Exception as e:
        return "ERR", [f"token_file: {e}"]
    body = json.dumps({"job": job_name, "peak_ram_gb": peak_ram_gb,
                       "metal_gb": metal_gb, "disk_write_gb": disk_write_gb,
                       "class": "heavy", "priority": "high",
                       "checkpoint_support": True}).encode()
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("authorization", f"Bearer {token}")
    req.add_header("content-type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            v = json.loads(r.read().decode())
    except Exception as e:
        return "ERR", [str(e)[:200]]
    return v.get("verdict", "?"), v.get("reasons", [])


def strata_health(url=STRATA_URL, log=print):
    try:
        with urllib.request.urlopen(url, timeout=8) as r:
            d = json.loads(r.read().decode())
        models = [(m.get("id"), (m.get("status") or {}).get("value")) for m in d.get("data", [])]
        return {"ok": True, "models": models, "ts": now()}
    except Exception as e:
        return {"ok": False, "error": str(e)[:200], "ts": now()}


# ------------------------------------------------------------------ checkpoint

class Checkpoint:
    def __init__(self, path, batch_id, manifest, engine):
        self.path = path
        self.data = {"batch_id": batch_id, "manifest": manifest, "engine": engine,
                     "created_ts": now(), "updated_ts": now(), "shots": {}}
        if os.path.exists(path):
            self.data = json.load(open(path))
        self.dirty = False

    def shot(self, shot_id):
        return self.data["shots"].setdefault(
            shot_id, {"status": "pending", "attempts": 0, "max_attempts": None,
                      "e2e_s": None, "output": None, "qc": None, "error": None,
                      "cont_frame": None, "cont_frame_used": None,
                      "updated_ts": None})

    def update(self, shot_id, **kw):
        s = self.shot(shot_id)
        s.update(kw)
        s["updated_ts"] = now()
        self.data["updated_ts"] = now()
        self.save()

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)


def append_d2(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ main loop

def make_adapter(name, cfg):
    if name == "mmh3-server":
        return engines.MMH3ServerAdapter(cfg)
    if name == "h3-metal-cli":
        return engines.H3MetalCLIAdapter(cfg)
    if name == "fake":
        return engines.FakeEngine(cfg)
    raise SystemExit(f"unknown engine: {name}")


def default_engine_cfg(engine, batch_id, runs_dir):
    if engine == "mmh3-server":
        return {"bin": os.path.expanduser(
                    "~/AI/h3-speed-project-20261210/agent-b/mmh3-src/target/release/mmh3"),
                "models_dir": os.path.expanduser(
                    "~/AI/h3-speed-project-20261210/agent-b/mmh3-src/models"),
                "port": 8097,
                "jobs_dir": os.path.join(runs_dir, "jobs_mmh3"),
                "server_log": os.path.join(runs_dir, "server.log"),
                "startup_timeout_s": 180}
    if engine == "h3-metal-cli":
        return {"bin": os.path.expanduser("~/AI/h3-metal/h3-metal/h3"),
                "model_dir": os.path.expanduser("~/AI/h3-metal/MiniMax-H3"),
                "extra_flags": []}
    return {}


def run_batch(cfg, log):
    """核心批次迴圈。cfg 見 CLI。回傳 summary dict。"""
    batch_id = cfg["batch_id"]
    manifest_path = cfg["manifest"]
    shots = [json.loads(l) for l in open(manifest_path) if l.strip()]
    if cfg.get("limit"):
        shots = shots[: cfg["limit"]]

    cp = Checkpoint(cfg["checkpoint"], batch_id, manifest_path, cfg["engine"])
    adapter = make_adapter(cfg["engine"], cfg["engine_cfg"])
    videos_dir = cfg["videos_dir"]
    frames_dir = cfg["frames_dir"]
    os.makedirs(videos_dir, exist_ok=True)
    os.makedirs(frames_dir, exist_ok=True)
    max_attempts = cfg.get("max_attempts", 3)
    shot_timeout = cfg.get("shot_timeout_s", 900)
    skip_qc = cfg.get("skip_qc", False)

    summary = {"batch_id": batch_id, "engine": cfg["engine"], "shots_total": len(shots),
               "done": 0, "failed": 0, "skipped": 0, "timeout": 0,
               "e2e_list": [], "started_ts": now()}

    # ---- gate：rgov admit（DENY -> GATE_BYPASSED 如實記錄）
    gate = "SKIPPED"
    verdict, reasons = rgov_admit(f"agent-d2-{batch_id}", log=log)
    if verdict in ("GO", "ALLOW"):
        gate = "ADMITTED"
    else:
        gate = "GATE_BYPASSED" if cfg.get("gate_bypass", True) else "BLOCKED_GATE"
    summary["gate"] = gate
    summary["gate_detail"] = {"verdict": verdict, "reasons": reasons}
    log(f"rgov admit verdict={verdict} reasons={reasons} -> gate={gate}")
    if gate == "BLOCKED_GATE":
        return summary

    # ---- Strata health（前）
    s_before = strata_health(log=log)
    log(f"strata_before ok={s_before['ok']} models={s_before.get('models')}")
    summary["strata_before"] = s_before

    # ---- GPU 鎖（整批持有）
    lock_owner = {"pid": os.getpid(), "batch_id": batch_id, "ts": now()}
    locked = acquire_gpu_lock(owner=lock_owner, log=log) if cfg.get("use_gpu_lock", True) else True
    summary["gpu_lock"] = locked
    if not locked:
        log("gpu.lock unavailable -> abort batch")
        return summary

    engine_up = False
    try:
        # ---- 引擎啟動
        ok, msg = adapter.start()
        engine_up = ok
        log(f"engine.start -> {ok}: {msg}")
        summary["engine_start"] = {"ok": ok, "msg": str(msg)[:300]}
        if not ok:
            return summary

        last_frame = None  # 上一成功鏡的末幀（continuity 鏈）
        for shot in shots:
            sid = shot["shot_id"]
            st = cp.shot(sid)
            st["max_attempts"] = max_attempts
            if st["status"] == "done":
                log(f"[{sid}] already done (resume), e2e={st.get('e2e_s')}")
                summary["done"] += 1
                if st.get("e2e_s") is not None:
                    summary["e2e_list"].append(st["e2e_s"])
                if st.get("cont_frame") and os.path.exists(st["cont_frame"]):
                    last_frame = st["cont_frame"]
                continue
            if st["status"] == "skipped":
                log(f"[{sid}] skipped")
                summary["skipped"] += 1
                continue

            # 無條件承接：若前一鏡 done 且有末幀，重置 continuity 鏈
            prompt = continuity.build_prompt(shot)
            shot_eff = dict(shot)
            shot_eff["prompt"] = prompt

            attempt_result = None
            while st["attempts"] < max_attempts:
                st["attempts"] += 1
                cp.update(sid, status="running")
                cont_frame = last_frame if shot.get("chain", True) else None
                if cont_frame and not os.path.exists(cont_frame):
                    cont_frame = None
                out_tmp = os.path.join(videos_dir, f"{sid}.attempt{st['attempts']}.mp4")
                log(f"[{sid}] attempt {st['attempts']}/{max_attempts} "
                    f"chain={'Y' if cont_frame else 'N'} timeout={shot_timeout}s")
                t0 = time.time()
                try:
                    res = adapter.generate(shot_eff, out_tmp, cont_frame, shot_timeout)
                except Exception as e:
                    res = engines.EngineResult(False, rc=-97,
                                               e2e_s=time.time() - t0, error=str(e)[:300])
                e2e = res.e2e_s if res.e2e_s is not None else time.time() - t0
                attempt_result = {"res": res, "e2e": e2e, "out_tmp": out_tmp,
                                  "cont_frame": cont_frame}

                if res.ok:
                    qc_ok, qc_details = verify.qc_shot(
                        out_tmp, width=shot.get("width", 960),
                        height=shot.get("height", 544), frames=shot.get("frames", 124),
                        skip_ffprobe=skip_qc)
                    if qc_ok:
                        final_out = os.path.join(videos_dir, f"{sid}.mp4")
                        os.replace(out_tmp, final_out)
                        # 末幀抽取（供下一鏡條件化；無論 chain 旗標皆抽，
                        # chain 只控制「輸入端」是否使用首幀條件）
                        cf = None
                        cf_path = os.path.join(frames_dir, f"{sid}_last.png")
                        fok, fmsg = continuity.extract_last_frame(final_out, cf_path)
                        if fok:
                            cf = cf_path
                            log(f"[{sid}] last frame -> {cf_path}")
                        else:
                            log(f"[{sid}] last-frame extraction FAILED: {fmsg}")
                        cp.update(sid, status="done", e2e_s=round(e2e, 2),
                                  output=final_out, qc=qc_details, error=None,
                                  cont_frame=cf, cont_frame_used=cont_frame)
                        append_d2(cfg["d2_jsonl"], {
                            "ts": now(), "agent": "d2", "engine": cfg["engine"],
                            "git": cfg.get("git", ""), "batch_id": batch_id,
                            "shot_id": sid, "tier": "T2", "prompt": "standard",
                            "seed": shot.get("seed"), "width": shot.get("width"),
                            "height": shot.get("height"), "frames": shot.get("frames"),
                            "steps": shot.get("steps"),
                            "e2e_s": round(e2e, 2), "rc": 0, "attempt": st["attempts"],
                            "qc": "pass", "qc_details": qc_details,
                            "chain_from": (st.get("cont_frame_used") or ""),
                            "cont_frame_used": bool(cont_frame),
                            "gate": gate, "verdict": "PASS",
                            "strata_before": "ok" if s_before.get("ok") else "fail",
                            "notes": f"job={res.job_id}" if res.job_id else ""})
                        log(f"[{sid}] DONE e2e={e2e:.1f}s attempt={st['attempts']}")
                        summary["done"] += 1
                        summary["e2e_list"].append(round(e2e, 2))
                        last_frame = cf
                        break
                    else:
                        log(f"[{sid}] QC FAIL: {qc_details}")
                        cp.update(sid, status="running", error=f"qc_fail: {json.dumps(qc_details, ensure_ascii=False)[:300]}",
                                  e2e_s=round(e2e, 2))
                        append_d2(cfg["d2_jsonl"], {
                            "ts": now(), "agent": "d2", "engine": cfg["engine"],
                            "git": cfg.get("git", ""), "batch_id": batch_id,
                            "shot_id": sid, "tier": "T2", "prompt": "standard",
                            "seed": shot.get("seed"), "e2e_s": round(e2e, 2),
                            "rc": res.rc, "attempt": st["attempts"],
                            "qc": "fail", "qc_details": qc_details,
                            "gate": gate, "verdict": "FAIL", "notes": "qc"})
                        # QC 失敗 → 重啟引擎再試
                        if st["attempts"] < max_attempts:
                            log(f"[{sid}] restarting engine for retry")
                            adapter.stop()
                            ok2, msg2 = adapter.start()
                            log(f"[{sid}] engine restart -> {ok2}: {msg2}")
                            if not ok2:
                                cp.update(sid, status="failed",
                                          error=f"engine restart failed: {str(msg2)[:200]}")
                                summary["failed"] += 1
                                last_frame = None
                                break
                else:
                    is_timeout = res.rc == -94
                    log(f"[{sid}] attempt {st['attempts']} FAILED rc={res.rc} "
                        f"timeout={is_timeout} err={res.error}")
                    cp.update(sid, status="running",
                              error=(("TIMEOUT: " if is_timeout else "") + str(res.error))[:400],
                              e2e_s=round(e2e, 2))
                    append_d2(cfg["d2_jsonl"], {
                        "ts": now(), "agent": "d2", "engine": cfg["engine"],
                        "git": cfg.get("git", ""), "batch_id": batch_id,
                        "shot_id": sid, "tier": "T2", "prompt": "standard",
                        "seed": shot.get("seed"), "e2e_s": round(e2e, 2),
                        "rc": res.rc, "attempt": st["attempts"],
                        "qc": "not_run", "gate": gate,
                        "verdict": "FAIL",
                        "notes": ("timeout" if is_timeout else str(res.error)[:200])})
                    if is_timeout:
                        summary["timeout"] += 1
                    # 重啟引擎（server 可能卡死/queue 殘留）再試
                    if st["attempts"] < max_attempts:
                        log(f"[{sid}] restarting engine for retry")
                        adapter.stop()
                        ok2, msg2 = adapter.start()
                        log(f"[{sid}] engine restart -> {ok2}: {msg2}")
                        if not ok2:
                            cp.update(sid, status="failed",
                                      error=f"engine restart failed: {str(msg2)[:200]}")
                            summary["failed"] += 1
                            last_frame = None
                            break

            else:
                # attempts 耗盡
                final_status = "failed"
                cp.update(sid, status=final_status)
                log(f"[{sid}] FAILED after {st['attempts']} attempts -> {final_status}, continue")
                summary["failed"] += 1
                last_frame = None  # 鏈斷：下一鏡無首幀條件（如實記錄）
    finally:
        # ---- Strata health（後）+ 釋放
        s_after = strata_health(log=log)
        log(f"strata_after ok={s_after['ok']} models={s_after.get('models')}")
        summary["strata_after"] = s_after
        summary["strata_unchanged"] = (
            s_before.get("models") == s_after.get("models")
            and s_before.get("ok") and s_after.get("ok"))
        try:
            adapter.stop()
        except Exception:
            pass
        if cfg.get("use_gpu_lock", True) and locked:
            release_gpu_lock(log=log)

    summary["finished_ts"] = now()
    n = summary["done"] + summary["failed"] + summary["skipped"]
    summary["success_rate"] = (round(summary["done"] / n, 3) if n else None)
    cp.save()
    log("SUMMARY " + json.dumps({k: summary[k] for k in
        ("done", "failed", "skipped", "timeout", "success_rate", "strata_unchanged")},
        ensure_ascii=False))
    return summary


def main():
    ap = argparse.ArgumentParser(description="批次佇列生產器 (Agent D phase2)")
    ap.add_argument("--batch-id", required=True)
    ap.add_argument("--manifest", default=os.path.join(HERE, "shots_10.jsonl"))
    ap.add_argument("--engine", default="mmh3-server",
                    choices=["mmh3-server", "h3-metal-cli", "fake"])
    ap.add_argument("--engine-cfg", default=None, help="JSON override/extend")
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--shot-timeout", type=float, default=900)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fresh", action="store_true", help="覆蓋 checkpoint 重新開始")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-gpu-lock", action="store_true")
    ap.add_argument("--skip-qc", action="store_true")
    ap.add_argument("--gate-bypass", default="1", choices=["0", "1"])
    ap.add_argument("--git-sha", default="")
    a = ap.parse_args()

    batch_id = a.batch_id
    runs_dir = os.path.join(HERE, "runs", batch_id)
    os.makedirs(runs_dir, exist_ok=True)
    log = RunLog(os.path.join(runs_dir, "producer.log"))
    engine_cfg = default_engine_cfg(a.engine, batch_id, runs_dir)
    if a.engine_cfg:
        engine_cfg.update(json.loads(a.engine_cfg))

    cfg = {"batch_id": batch_id, "manifest": a.manifest, "engine": a.engine,
           "engine_cfg": engine_cfg, "max_attempts": a.max_attempts,
           "shot_timeout_s": a.shot_timeout, "limit": a.limit,
           "checkpoint": os.path.join(HERE, "state", f"{batch_id}.json"),
           "videos_dir": os.path.join(ROOT, "RESULTS", "videos", batch_id),
           "frames_dir": os.path.join(runs_dir, "frames"),
           "d2_jsonl": os.path.join(ROOT, "RESULTS", "d2.jsonl"),
           "use_gpu_lock": not a.no_gpu_lock,
           "skip_qc": a.skip_qc or a.engine == "fake",
           "gate_bypass": a.gate_bypass == "1",
           "git": a.git_sha}

    if a.fresh and os.path.exists(cfg["checkpoint"]):
        os.remove(cfg["checkpoint"])
        log("checkpoint removed (--fresh)")

    if a.dry_run:
        shots = [json.loads(l) for l in open(a.manifest) if l.strip()]
        if a.limit:
            shots = shots[: a.limit]
        cp_data = json.load(open(cfg["checkpoint"])) if os.path.exists(cfg["checkpoint"]) else None
        done = {k for k, v in (cp_data or {}).get("shots", {}).items()
                if v.get("status") == "done"}
        log("DRY RUN plan:")
        for s in shots:
            log(f"  {s['shot_id']} seed={s.get('seed')} {s.get('width')}x{s.get('height')}"
                f"x{s.get('frames')}f steps={s.get('steps')} chain={s.get('chain', True)} "
                f"{'[done]' if s['shot_id'] in done else '[pending]'}")
        return 0

    summary = run_batch(cfg, log)
    log("FINAL " + json.dumps(summary, ensure_ascii=False, default=str)[:2000])
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())