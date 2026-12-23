"""Thin wrappers around the ffmpeg / ffprobe binaries."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
from functools import lru_cache
from typing import Callable, Dict, List, Optional

from .paths import ROOT

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class CancelledError(RuntimeError):
    pass


@lru_cache(maxsize=None)
def find_binary(name: str) -> Optional[str]:
    """Locate ffmpeg/ffprobe: env override, bundled ./bin, then PATH."""
    env = os.getenv(name.upper() + "_PATH")
    if env and os.path.exists(env):
        return env
    exe = name + (".exe" if os.name == "nt" else "")
    local = ROOT / "bin" / exe
    if local.exists():
        return str(local)
    return shutil.which(name)


def ffmpeg() -> str:
    b = find_binary("ffmpeg")
    if not b:
        raise RuntimeError("ffmpeg not found. Install it (winget install Gyan.FFmpeg / brew install ffmpeg / apt install ffmpeg) or drop it in ./bin")
    return b


def ffprobe() -> str:
    b = find_binary("ffprobe")
    if not b:
        raise RuntimeError("ffprobe not found. It ships with ffmpeg.")
    return b


def run(cmd: List[str], cwd: Optional[str] = None, timeout: Optional[float] = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, creationflags=CREATE_NO_WINDOW,
    )


def probe(path: str) -> Dict:
    r = run([ffprobe(), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path], timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {r.stderr.strip()[:400]}")
    return json.loads(r.stdout or "{}")


def media_info(path: str) -> Dict:
    """Compact summary: duration, width, height, fps, has_audio, codecs."""
    data = probe(path)
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    fps = 30.0
    if v:
        for key in ("avg_frame_rate", "r_frame_rate"):
            num, _, den = (v.get(key) or "0/0").partition("/")
            try:
                if float(den or 1) and float(num) > 0:
                    fps = float(num) / float(den or 1)
                    break
            except ValueError:
                pass
    duration = float(data.get("format", {}).get("duration") or (v or {}).get("duration") or 0)
    return {
        "duration": duration,
        "width": int(v.get("width", 0)) if v else 0,
        "height": int(v.get("height", 0)) if v else 0,
        "fps": round(fps, 3),
        "has_video": v is not None,
        "has_audio": a is not None,
        "video_codec": v.get("codec_name") if v else None,
        "audio_codec": a.get("codec_name") if a else None,
        "size_bytes": int(data.get("format", {}).get("size") or 0),
    }


def run_with_progress(
    cmd: List[str],
    duration: float,
    on_progress: Optional[Callable[[float], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    cwd: Optional[str] = None,
) -> None:
    """Run ffmpeg with `-progress pipe:1`, reporting 0..1 and honouring cancel."""
    full = [cmd[0], "-hide_banner", "-nostats", "-progress", "pipe:1"] + cmd[1:]
    proc = subprocess.Popen(
        full, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        encoding="utf-8", errors="replace", creationflags=CREATE_NO_WINDOW,
    )
    err_lines: List[str] = []

    def _drain():
        assert proc.stderr is not None
        for line in proc.stderr:
            err_lines.append(line)
            if len(err_lines) > 400:
                del err_lines[:200]

    t = threading.Thread(target=_drain, daemon=True)
    t.start()
    assert proc.stdout is not None
    for line in proc.stdout:
        if cancel_event is not None and cancel_event.is_set():
            proc.kill()
            proc.wait()
            raise CancelledError("cancelled")
        m = re.match(r"out_time_(?:us|ms)=(\d+)", line.strip())
        if m and on_progress and duration > 0:
            on_progress(min(1.0, int(m.group(1)) / 1_000_000 / duration))
    proc.wait()
    t.join(timeout=5)
    if proc.returncode != 0:
        tail = "".join(err_lines[-25:])
        raise RuntimeError(f"ffmpeg failed (code {proc.returncode}):\n{tail}")


@lru_cache(maxsize=None)
def nvenc_available() -> bool:
    """True if h264_nvenc can actually encode a frame on this machine."""
    try:
        r = run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                 "color=black:s=256x256:d=0.2", "-c:v", "h264_nvenc", "-f", "null", "-"], timeout=30)
        return r.returncode == 0
    except Exception:
        return False


def pick_encoder(preference: str = "auto") -> str:
    if preference == "libx264":
        return "libx264"
    if preference == "h264_nvenc":
        return "h264_nvenc" if nvenc_available() else "libx264"
    return "h264_nvenc" if nvenc_available() else "libx264"


def encoder_args(encoder: str, crf: int = 20) -> List[str]:
    if encoder == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", str(crf + 1),
                "-b:v", "0", "-profile:v", "high", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-profile:v", "high",
            "-pix_fmt", "yuv420p"]
