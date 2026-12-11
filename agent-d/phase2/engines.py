"""引擎適配層（Phase2 Agent D）。

將影片生成引擎抽象化，讓佇列生產器 producer.py 與引擎解耦：
  - mmh3-server  : mmh3 HTTP 常駐伺服器（POST /v1/generations，模型常駐 worker）
  - h3-metal-cli : h3-metal 單發 CLI（每鏡 cold）
  - fake         : 腳本化結果，供單元測試（不碰 GPU）

所有 adapter 實作同一介面：
  start()  -> (ok: bool, msg: str)   引擎備就緒（server 啟動/健康檢查）
  generate(shot, out_path, cont_frame, timeout_s) -> EngineResult
  stop()                               釋放引擎（server 进程终止等）
  health() -> dict                    健康狀態快照
"""
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
import uuid


class EngineResult:
    """一次 generate 呼叫的結果。rc==0 且 ok 才算成功。"""

    def __init__(self, ok, rc=0, e2e_s=None, error=None, job_id=None, notes=None):
        self.ok = bool(ok)
        self.rc = rc
        self.e2e_s = e2e_s
        self.error = error
        self.job_id = job_id
        self.notes = notes or {}

    def to_dict(self):
        return {"ok": self.ok, "rc": self.rc, "e2e_s": self.e2e_s,
                "error": self.error, "job_id": self.job_id, "notes": self.notes}


# ---------------------------------------------------------------- HTTP helpers

def http_json(url, method="GET", body=None, headers=None, timeout=15):
    data = body.encode() if isinstance(body, str) else body
    req = urllib.request.Request(url, data=data, method=method)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def http_get_bytes(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def http_post_multipart(url, fields, files, timeout=60):
    """files: {name: path}; fields: {name: str}。回傳 (status, parsed_json_or_text)。"""
    boundary = "----d2queue" + uuid.uuid4().hex
    parts = []
    for name, value in (fields or {}).items():
        parts.append(f"--{boundary}\r\n"
                     f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                     f"{value}\r\n".encode())
    for name, path in (files or {}).items():
        fname = os.path.basename(path)
        with open(path, "rb") as f:
            content = f.read()
        parts.append(f"--{boundary}\r\n"
                     f'Content-Disposition: form-data; name="{name}"; filename="{fname}"\r\n'
                     f"Content-Type: application/octet-stream\r\n\r\n".encode())
        parts.append(content)
        parts.append(b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(parts)
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            try:
                return r.status, json.loads(raw)
            except Exception:
                return r.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw


# ---------------------------------------------------------------- base

class EngineAdapter:
    name = "base"

    def __init__(self, cfg):
        self.cfg = cfg or {}

    def start(self):
        raise NotImplementedError

    def generate(self, shot, out_path, cont_frame, timeout_s):
        raise NotImplementedError

    def stop(self):
        pass

    def health(self):
        return {}


# ---------------------------------------------------------------- mmh3 server

class MMH3ServerAdapter(EngineAdapter):
    """mmh3 HTTP 常駐伺服器。cfg keys:
    bin, models_dir, port (default 8097), jobs_dir, server_log,
    startup_timeout_s (default 180), poll_interval_s (default 2)
    """
    name = "mmh3-server"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.proc = None
        self.base = f"http://127.0.0.1:{cfg.get('port', 8097)}"

    def start(self):
        binp = self.cfg["bin"]
        jobs_dir = self.cfg["jobs_dir"]
        os.makedirs(jobs_dir, exist_ok=True)
        # 舊 server 可能尚未釋放 port（前次 stop 後殘留）→ 先等
        self._wait_port_free(timeout_s=self.cfg.get("port_free_timeout_s", 90))
        logf = open(self.cfg.get("server_log", os.path.join(jobs_dir, "..", "server.log")), "ab")
        cmd = [binp, "server",
               "--listen", f"127.0.0.1:{self.cfg.get('port', 8097)}",
               "--jobs", jobs_dir,
               "--models", self.cfg["models_dir"]]
        idle = self.cfg.get("idle_unload_s")
        if idle:
            cmd += ["--idle-unload", str(idle)]
        self.proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        t0 = time.time()
        deadline = t0 + self.cfg.get("startup_timeout_s", 420)
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False, f"server exited rc={self.proc.returncode} (see {self.cfg.get('server_log')})"
            try:
                st = http_json(self.base + "/v1/status", timeout=5)
                return True, f"server up after {time.time()-t0:.1f}s status={json.dumps(st)[:200]}"
            except Exception:
                time.sleep(2)
        return False, "server startup timeout"

    def _wait_port_free(self, timeout_s=90):
        """等待舊 server 釋放 port（restart 後殘留 socket 導致 connection refused/timeout）。"""
        import socket
        port = self.cfg.get("port", 8097)
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(1)
                if s.connect_ex(("127.0.0.1", port)) != 0:
                    return True
            time.sleep(2)
        return False

    def generate(self, shot, out_path, cont_frame, timeout_s):
        t0 = time.time()
        fields = {"prompt": shot["prompt"],
                  "seed": str(shot.get("seed", 42124)),
                  "width": str(shot.get("width", 960)),
                  "height": str(shot.get("height", 544)),
                  "frames": str(shot.get("frames", 124))}
        if shot.get("steps") is not None:
            fields["steps"] = str(shot["steps"])
        if shot.get("patch"):
            fields["patch"] = shot["patch"]  # models dir 內的檔名
        files = {}
        if cont_frame:
            files["first-frame"] = cont_frame
        try:
            status, resp = http_post_multipart(self.base + "/v1/generations", fields, files)
        except Exception as e:
            return EngineResult(False, rc=-90, e2e_s=time.time() - t0, error=f"POST failed: {e}")
        if status != 202 or not isinstance(resp, dict) or "id" not in resp:
            return EngineResult(False, rc=status if isinstance(status, int) else -91,
                                e2e_s=time.time() - t0,
                                error=f"POST /v1/generations -> {status}: {str(resp)[:300]}")
        job_id = resp["id"]
        # poll：單次 HTTP timeout 拉長＋瞬態錯誤寬限（全解析度下 server 運算忙，
        # /v1/generations/<id> 可能超過 10s 才回應；舊版一次 poll 異常即判死 rc=-92）
        poll = self.cfg.get("poll_interval_s", 2)
        poll_http_timeout = self.cfg.get("poll_http_timeout_s", 30)
        poll_err_grace_s = self.cfg.get("poll_err_grace_s", 240)
        deadline = t0 + timeout_s
        state = "unknown"
        err_since = None
        last_err = None
        while time.time() < deadline:
            try:
                st = http_json(f"{self.base}/v1/generations/{job_id}",
                               timeout=poll_http_timeout)
                err_since = None
            except Exception as e:
                last_err = e
                if err_since is None:
                    err_since = time.time()
                elif time.time() - err_since > poll_err_grace_s:
                    return EngineResult(False, rc=-92, e2e_s=time.time() - t0,
                                        error=f"poll failed (grace {poll_err_grace_s}s exceeded): {e}",
                                        job_id=job_id)
                time.sleep(poll)
                continue
            state = st.get("state")
            if state == "done":
                break
            if state == "failed":
                return EngineResult(False, rc=-93, e2e_s=time.time() - t0,
                                    error=f"job failed: {str(st.get('error'))[:300]}", job_id=job_id)
            time.sleep(poll)
        else:
            return EngineResult(False, rc=-94, e2e_s=time.time() - t0,
                                error=f"TIMEOUT after {timeout_s}s (job {job_id} state={state})",
                                job_id=job_id)
        # fetch video
        try:
            data = http_get_bytes(f"{self.base}/v1/generations/{job_id}/video", timeout=300)
            with open(out_path, "wb") as f:
                f.write(data)
        except Exception as e:
            return EngineResult(False, rc=-95, e2e_s=time.time() - t0,
                                error=f"video fetch failed: {e}", job_id=job_id)
        e2e = time.time() - t0
        return EngineResult(True, rc=0, e2e_s=e2e, job_id=job_id,
                            notes={"server_seconds": st.get("seconds")})

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), 15)  # SIGTERM
                for _ in range(20):
                    if self.proc.poll() is not None:
                        break
                    time.sleep(0.5)
                if self.proc.poll() is None:
                    os.killpg(os.getpgid(self.proc.pid), 9)
            except Exception:
                pass
        self.proc = None

    def health(self):
        try:
            return http_json(self.base + "/v1/status", timeout=5)
        except Exception as e:
            return {"error": str(e)}


# ---------------------------------------------------------------- h3-metal CLI

class H3MetalCLIAdapter(EngineAdapter):
    """h3-metal 單發 CLI。cfg keys: bin, model_dir, extra_flags(list, 可為空)"""
    name = "h3-metal-cli"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.logf = None

    def start(self):
        # --info 輕量健康檢查（不載入權重映射）
        try:
            r = subprocess.run([self.cfg["bin"], "--info", "-d", self.cfg["model_dir"]],
                               capture_output=True, text=True, timeout=120)
            return r.returncode == 0, (r.stdout or r.stderr)[:200]
        except Exception as e:
            return False, str(e)

    def generate(self, shot, out_path, cont_frame, timeout_s):
        t0 = time.time()
        cmd = [self.cfg["bin"], "-d", self.cfg["model_dir"],
               "-p", shot["prompt"], "-o", out_path,
               "--width", str(shot.get("width", 960)),
               "--height", str(shot.get("height", 544)),
               "--frames", str(shot.get("frames", 124)),
               "--seed", str(shot.get("seed", 42124))]
        if shot.get("steps") is not None:
            cmd += ["--steps", str(shot["steps"])]
        if cont_frame:
            cmd += ["--first-frame", cont_frame]
        cmd += self.cfg.get("extra_flags", [])
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            e2e = time.time() - t0
            if r.returncode == 0 and os.path.exists(out_path):
                return EngineResult(True, rc=0, e2e_s=e2e,
                                    notes={"stderr_tail": (r.stderr or "")[-300:]})
            return EngineResult(False, rc=r.returncode if r.returncode is not None else -96,
                                e2e_s=e2e,
                                error=(r.stderr or r.stdout or "")[-400:],
                                notes={"stderr_tail": (r.stderr or "")[-300:]})
        except subprocess.TimeoutExpired:
            return EngineResult(False, rc=-94, e2e_s=time.time() - t0,
                                error=f"TIMEOUT after {timeout_s}s")

    def stop(self):
        pass


# ---------------------------------------------------------------- fake (tests)

class FakeEngine(EngineAdapter):
    """cfg keys: script=[{ok,rc,e2e_s,error,sleep,qc_ok}...], skip_qc=True,
    out_mp4_bytes=0。每次 generate 消費 script 下一項；用盡後重複最後一項。"""
    name = "fake"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.calls = []

    def start(self):
        return True, "fake engine started"

    def generate(self, shot, out_path, cont_frame, timeout_s):
        script = self.cfg.get("script") or [{"ok": True, "e2e_s": 1.0}]
        idx = min(len(self.calls), len(script) - 1)
        item = dict(script[idx])
        self.calls.append({"shot_id": shot.get("shot_id"), "cont_frame": cont_frame, **item})
        t0 = time.time()
        sleep_s = float(item.get("sleep", 0))
        deadline = t0 + timeout_s
        while time.time() < t0 + min(sleep_s, timeout_s):
            time.sleep(0.05)
        if sleep_s > timeout_s:
            return EngineResult(False, rc=-94, e2e_s=time.time() - t0,
                                error=f"TIMEOUT after {timeout_s}s (fake)")
        # 寫出輸出檔（fixture 真 mp4 → 末幀抽取可實際運作；否則假 bytes）
        if item.get("ok", True):
            fixture = self.cfg.get("fixture_mp4")
            if fixture and os.path.exists(fixture):
                with open(fixture, "rb") as src, open(out_path, "wb") as f:
                    f.write(src.read())
            else:
                with open(out_path, "wb") as f:
                    f.write(b"\x00fake-mp4" * 8)
        e2e = item.get("e2e_s", 1.0)
        if item.get("ok", True):
            return EngineResult(True, rc=0, e2e_s=e2e)
        return EngineResult(False, rc=item.get("rc", -1), e2e_s=e2e,
                            error=item.get("error", "fake failure"))

    def stop(self):
        pass