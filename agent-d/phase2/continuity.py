"""角色一致性 + 前後鏡頭銜接（Phase2 Agent D）。

策略：
  1. seed 固定（標準 prompt seed=42124，BENCH_SPEC）— 跨鏡一致的角色/風格條件。
  2. 末幀→首幀條件：第 N 鏡成功後用 ffmpeg 抽出最後幀 PNG，
     第 N+1 鏡以 --first-frame / first-frame 欄位條件化 → 場景無縫銜接。
  3. prompt 銜接矩陣（可選）：shot spec 可帶 prompt_suffix，附加在標準 prompt 後
     （例如鏡頭方向變化），預設空字串＝完全同 prompt，凸顯條件化机制本身。
"""
import os
import subprocess


def extract_last_frame(mp4_path, out_png, seek_s=0.35):
    """抽出 mp4 最後幀存 PNG。回傳 (ok, msg)。"""
    cmd = ["ffmpeg", "-y", "-sseof", f"-{seek_s}", "-i", mp4_path,
           "-update", "1", "-frames:v", "1", out_png]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return False, "ffmpeg last-frame timeout"
    if r.returncode == 0 and os.path.exists(out_png) and os.path.getsize(out_png) > 0:
        return True, out_png
    return False, f"ffmpeg rc={r.returncode} stderr={r.stderr[-200:]}"


def build_prompt(shot):
    """標準 prompt + 可選銜接 suffix（prompt 銜接矩陣）。"""
    p = shot["prompt"]
    suffix = shot.get("prompt_suffix") or ""
    return (p + " " + suffix).strip() if suffix else p