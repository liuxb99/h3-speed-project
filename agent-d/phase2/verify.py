"""每鏡 QC：ffprobe 驗證 h264 影片軌 + aac 音訊軌 + 尺寸 + 時長（Phase2 Agent D）。"""
import json
import subprocess


def probe(mp4_path):
    cmd = ["ffprobe", "-v", "error",
           "-show_entries",
           "stream=codec_type,codec_name,width,height,sample_rate,duration,nb_frames",
           "-show_entries", "format=duration",
           "-of", "json", mp4_path]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        return None, r.stderr[-300:]
    try:
        return json.loads(r.stdout), None
    except Exception as e:
        return None, f"json parse: {e}"


def qc_shot(mp4_path, width=960, height=544, frames=124, fps=24,
            dur_tol_s=0.75, skip_ffprobe=False):
    """回傳 (ok: bool, details: dict)。
    驗證：video=h264 且尺寸符合；audio=aac 存在；時長 ≈ frames/fps（±tol）。
    skip_ffprobe=True 時只做檔案存在+非空檢查（fake engine 測試用）。
    """
    import os
    if not os.path.exists(mp4_path) or os.path.getsize(mp4_path) == 0:
        return False, {"reason": "missing_or_empty_file"}
    if skip_ffprobe:
        return True, {"fake": True, "bytes": os.path.getsize(mp4_path)}
    data, err = probe(mp4_path)
    if data is None:
        return False, {"reason": f"ffprobe_error: {err}"}
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    details = {"video": video, "audio": audio}
    ok = True
    reasons = []
    details["reasons"] = reasons
    if video is None:
        ok = False
        details["reason"] = "no_video_stream"
    else:
        if video.get("codec_name") != "h264":
            ok = False
            details["video_codec"] = video.get("codec_name")
            reasons.append(f"video_codec={video.get('codec_name')}!=h264")
        if int(video.get("width") or 0) != width or int(video.get("height") or 0) != height:
            ok = False
            reasons.append(
                f"size={video.get('width')}x{video.get('height')}!={width}x{height}")
    if audio is None:
        ok = False
        reasons.append("no_audio_stream")
    else:
        if audio.get("codec_name") != "aac":
            ok = False
            reasons.append(f"audio_codec={audio.get('codec_name')}!=aac")
    # 時長檢查：優先用影片軌 duration，其次 format duration
    dur = None
    if video and video.get("duration"):
        try:
            dur = float(video["duration"])
        except Exception:
            dur = None
    if dur is None and data.get("format", {}).get("duration"):
        try:
            dur = float(data["format"]["duration"])
        except Exception:
            dur = None
    if dur is not None:
        expect = frames / fps
        details["duration_s"] = round(dur, 3)
        details["expect_s"] = round(expect, 3)
        if abs(dur - expect) > dur_tol_s:
            ok = False
            details.setdefault("reasons", []).append(
                f"duration={dur:.2f}s expect~{expect:.2f}s")
    else:
        reasons.append("duration_unknown")
    return ok, details