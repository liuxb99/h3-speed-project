#!/usr/bin/env python3
"""佇列生產器單元測試（fake engine，不碰 GPU）。

測試面：
  T1 全成功：10 鏡 done、checkpoint 狀態、d2.jsonl 筆數、continuity 鏈傳遞
  T2 重試：第 3 鏡失敗一次後成功 → attempts=2 done
  T3 耗盡跳過：第 5 鏡永遠失敗 → failed，後續鏡繼續（批次不中斷）
  T4 斷點續跑：pre-seed checkpoint 1-3 done → 只生成 4-10
  T5 逾時：shot timeout < fake sleep → TIMEOUT 記錄 + 重試路徑
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import producer  # noqa: E402

PROMPT = "test prompt: a red fox in a forest."


def make_manifest(dirpath, n=10, fail_ids=(), fail_times=None):
    path = os.path.join(dirpath, "manifest.jsonl")
    os.makedirs(dirpath, exist_ok=True)
    fail_times = fail_times or {}
    with open(path, "w") as f:
        for i in range(1, n + 1):
            s = {"shot_id": f"s{i:02d}", "prompt": PROMPT, "seed": 42124,
                 "width": 960, "height": 544, "frames": 124, "steps": 4,
                 "chain": i > 1}
            if f"s{i:02d}" in fail_ids:
                s["_fail_times"] = fail_times.get(f"s{i:02d}", 99)
            f.write(json.dumps(s) + "\n")
    return path


class ScriptedFake(producer.engines.FakeEngine):
    """依 shot_id 的 _fail_times 決定前 N 次失敗。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.fail_counts = {}

    def generate(self, shot, out_path, cont_frame, timeout_s):
        sid = shot.get("shot_id")
        want = shot.get("_fail_times", 0)
        n = self.fail_counts.get(sid, 0)
        self.fail_counts[sid] = n + 1
        if n < want:
            self.calls.append({"shot_id": sid, "cont_frame": cont_frame, "fail": True})
            return producer.engines.EngineResult(
                False, rc=-1, e2e_s=0.5, error=f"scripted fail #{n+1} for {sid}")
        return super().generate(shot, out_path, cont_frame, timeout_s)


def make_fixture(dirpath):
    """真的小 mp4（0.5s 紅色），讓末幀抽取在測試中實際運作。"""
    fx = os.path.join(dirpath, "fixture.mp4")
    if not os.path.exists(fx):
        subprocess.run(["ffmpeg", "-y", "-f", "lavfi",
                        "-i", "color=c=red:s=96x64:d=0.5:r=24",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", fx],
                       capture_output=True, timeout=120)
    return fx


def run_case(name, manifest, engine_cfg=None, max_attempts=3, shot_timeout=900.0,
             preseed=None, expect=None):
    tmp = tempfile.mkdtemp(prefix="d2test_")
    batch = f"t_{name}"
    engine_cfg = dict(engine_cfg or {})
    engine_cfg["fixture_mp4"] = make_fixture(tmp)
    cfg = {"batch_id": batch, "manifest": manifest, "engine": "fake",
           "engine_cfg": dict(engine_cfg or {}), "max_attempts": max_attempts,
           "shot_timeout_s": shot_timeout, "limit": None,
           "checkpoint": os.path.join(tmp, "cp.json"),
           "videos_dir": os.path.join(tmp, "videos"),
           "frames_dir": os.path.join(tmp, "frames"),
           "d2_jsonl": os.path.join(tmp, "d2.jsonl"),
           "use_gpu_lock": False, "skip_qc": True, "gate_bypass": True,
           "git": "test"}
    log = producer.RunLog(os.path.join(tmp, "producer.log"))
    # 攛截 fake adapter 以注入腳本
    orig_make = producer.make_adapter
    holder = {}

    def make(name_, cfg_):
        ad = orig_make(name_, cfg_)
        holder["ad"] = ad
        return ad

    # 注入 _fail_times 支援：monkeypatch ScriptedFake 進 make_adapter
    def make2(name_, cfg_):
        if name_ == "fake":
            ad = ScriptedFake(cfg_)
            # 把 manifest 的 _fail_times 帶進 shot（run_batch 已傳原 shot dict）
            holder["ad"] = ad
            return ad
        return orig_make(name_, cfg_)

    producer.make_adapter = make2
    try:
        if preseed:
            preseed = json.loads(json.dumps(preseed).replace("/fake", tmp))
            for v in preseed.get("shots", {}).values():
                cf = v.get("cont_frame")
                if cf:
                    os.makedirs(os.path.dirname(cf), exist_ok=True)
                    with open(cf, "wb") as f:
                        f.write(b"\x89PNG fake frame")
            os.makedirs(os.path.dirname(cfg["checkpoint"]), exist_ok=True)
            json.dump(preseed, open(cfg["checkpoint"], "w"))
        summary = producer.run_batch(cfg, log)
    finally:
        producer.make_adapter = orig_make
    ad = holder.get("ad")
    ok, msgs = True, []

    def check(cond, msg):
        nonlocal ok
        if not cond:
            ok = False
            msgs.append(msg)

    cp = json.load(open(cfg["checkpoint"]))
    shots = cp["shots"]
    d2_lines = [json.loads(l) for l in open(cfg["d2_jsonl"])] if os.path.exists(cfg["d2_jsonl"]) else []
    expect = expect or {}
    check(summary["done"] == expect.get("done"), f"done={summary['done']} expect {expect.get('done')}")
    check(summary["failed"] == expect.get("failed", 0), f"failed={summary['failed']} expect {expect.get('failed', 0)}")
    for sid, st in expect.get("statuses", {}).items():
        check(shots.get(sid, {}).get("status") == st, f"{sid} status={shots.get(sid,{}).get('status')} expect {st}")
    for sid, att in expect.get("attempts", {}).items():
        check(shots.get(sid, {}).get("attempts") == att, f"{sid} attempts={shots.get(sid,{}).get('attempts')} expect {att}")
    if ad is not None:
        check(len(ad.calls) == expect.get("calls", len(ad.calls)),
              f"calls={len(ad.calls)} expect {expect.get('calls')}")
        # continuity：chain 鏡（除第一鏡與鏈斷後）應收到 cont_frame
        for c in expect.get("cont_frames", []):
            sid = c[0]
            call = next((x for x in ad.calls if x["shot_id"] == sid), None)
            check(call is not None and (call["cont_frame"] is not None) == c[1],
                  f"{sid} cont_frame={call and call['cont_frame']} expect set={c[1]}")
    check(len(d2_lines) == expect.get("d2_records", len(d2_lines)),
          f"d2 records={len(d2_lines)} expect {expect.get('d2_records')}")
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}: " + ("; ".join(msgs) if msgs else "all checks ok"))
    if not ok:
        print("  checkpoint:", json.dumps({k: v.get("status") for k, v in shots.items()}))
    shutil.rmtree(tmp, ignore_errors=True)
    return ok


def main():
    tmp = tempfile.mkdtemp(prefix="d2test_manifests_")
    results = []

    # T1 全成功 + continuity 鏈
    m1 = make_manifest(os.path.join(tmp, "t1"))
    results.append(run_case("T1_all_success", m1,
                            expect={"done": 10, "failed": 0, "d2_records": 10,
                                    "cont_frames": [("s01", False), ("s02", True),
                                                    ("s10", True)]}))
    # T2 重試後成功
    m2 = make_manifest(os.path.join(tmp, "t2"), fail_ids={"s03"}, fail_times={"s03": 1})
    results.append(run_case("T2_retry_success", m2,
                            expect={"done": 10, "failed": 0,
                                    "statuses": {"s03": "done"},
                                    "attempts": {"s03": 2}, "calls": 11,
                                    "d2_records": 11}))
    # T3 耗盡跳過、批次繼續
    m3 = make_manifest(os.path.join(tmp, "t3"), fail_ids={"s05"}, fail_times={"s05": 99})
    results.append(run_case("T3_exhaust_skip", m3, max_attempts=2,
                            expect={"done": 9, "failed": 1,
                                    "statuses": {"s05": "failed", "s06": "done", "s10": "done"},
                                    "attempts": {"s05": 2}, "calls": 11,
                                    "d2_records": 11,
                                    # s05 失敗 → 鏈斷 → s06 無 cont_frame
                                    "cont_frames": [("s05", True), ("s06", False)]}))
    # T4 斷點續跑
    m4 = make_manifest(os.path.join(tmp, "t4"))
    preseed = {"batch_id": "t_T4", "shots": {
        f"s{i:02d}": {"status": "done", "attempts": 1, "e2e_s": 80.0 + i,
                      "output": f"/fake/s{i:02d}.mp4", "qc": {"fake": True},
                      "error": None,
                      "cont_frame": f"/fake/frames/s{i:02d}_last.png" if i < 4 else None,
                      "cont_frame_used": None, "updated_ts": "x"}
        for i in range(1, 5)}}
    # s01-s03 done 且有 cont_frame；s04 done 但 cont_frame=None（模擬抽幀失敗）
    results.append(run_case("T4_resume", m4, preseed=preseed,
                            expect={"done": 10, "failed": 0, "calls": 6,
                                    "cont_frames": [("s05", True)],
                                    "d2_records": 6}))
    # T5 逾時 → 重試 → 成功：位置腳本，call#2（s02 attempt1）sleep>timeout，其後成功
    m5 = make_manifest(os.path.join(tmp, "t5"))
    script = [{"ok": True, "e2e_s": 0.2, "sleep": 0} for _ in range(12)]
    script[1] = {"ok": True, "e2e_s": 1.0, "sleep": 3.0}  # s02 attempt1 逾時
    results.append(run_case("T5_timeout_retry", m5, shot_timeout=1.0,
                            engine_cfg={"script": script},
                            expect={"done": 10, "failed": 0, "calls": 11,
                                    "d2_records": 11}))
    # T5b 純逾時：全部 sleep 3s > timeout 1s → 每鏡 timeout 後耗盡
    m5b = make_manifest(os.path.join(tmp, "t5b"))
    results.append(run_case("T5b_all_timeout", m5b, shot_timeout=1.0,
                            engine_cfg={"script": [{"ok": True, "e2e_s": 3.0, "sleep": 3.0}]},
                            max_attempts=2,
                            expect={"done": 0, "failed": 10, "calls": 20,
                                    "d2_records": 20}))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{sum(results)}/{len(results)} test cases PASS")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())