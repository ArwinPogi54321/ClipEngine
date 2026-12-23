"""Dependency health check shown in Settings."""
from __future__ import annotations

import importlib.util
import platform
import sys
from typing import Any, Dict

from . import ffmpeg_utils as ff
from .config import get_settings
from .paths import models_dir


def _ver(binary: str) -> str:
    try:
        r = ff.run([binary, "-version"], timeout=15)
        return (r.stdout or "").splitlines()[0][:120]
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


def check(deep: bool = False) -> Dict[str, Any]:
    out: Dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    fb, pb = ff.find_binary("ffmpeg"), ff.find_binary("ffprobe")
    out["ffmpeg"] = {"ok": bool(fb), "path": fb, "version": _ver(fb) if fb else None}
    out["ffprobe"] = {"ok": bool(pb), "path": pb, "version": _ver(pb) if pb else None}
    if fb:
        r = ff.run([fb, "-hide_banner", "-filters"], timeout=15)
        out["ffmpeg"]["libass"] = " ass " in (r.stdout or "")
        out["ffmpeg"]["nvenc"] = ff.nvenc_available()
    from .engine import transcriber
    n = transcriber.cuda_device_count()
    dev, ct, model = transcriber.resolve_runtime(**{k: get_settings()["whisper"][k] for k in ("device", "compute_type", "model")})
    gpu: Dict[str, Any] = {"cuda_devices": n, "ok": n > 0}
    try:
        r = ff.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], timeout=10)
        if r.returncode == 0:
            gpu["name"] = r.stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    out["gpu"] = gpu
    out["whisper"] = {"ok": importlib.util.find_spec("faster_whisper") is not None, "device": dev,
                      "compute_type": ct, "model": model}
    if deep and out["whisper"]["ok"]:
        try:
            _m, (model, dev, ct) = transcriber.load_model(**{k: get_settings()["whisper"][k] for k in ("device", "compute_type", "model")})
            out["whisper"].update({"loaded": True, "device": dev, "compute_type": ct, "model": model})
        except Exception as e:  # noqa: BLE001
            out["whisper"].update({"loaded": False, "error": str(e)[:300]})
    out["face_tracking"] = {
        "mediapipe": importlib.util.find_spec("mediapipe") is not None,
        "model": (models_dir() / "blaze_face_short_range.tflite").exists(),
        "yunet": (models_dir() / "face_detection_yunet_2023mar.onnx").exists(),
        "opencv": importlib.util.find_spec("cv2") is not None,
    }
    out["face_tracking"]["ok"] = out["face_tracking"]["opencv"]
    out["yt_dlp"] = {"ok": importlib.util.find_spec("yt_dlp") is not None}
    out["playwright"] = {"ok": importlib.util.find_spec("playwright") is not None}
    from .engine.llm import ollama_status, resolve_provider
    llm = get_settings()["llm"]
    out["llm"] = {"configured": llm["provider"], "resolved": resolve_provider(llm), "ollama": ollama_status(llm["ollama_url"], 1.5),
                  "openai_key": bool(llm.get("openai_api_key")), "gemini_key": bool(llm.get("gemini_api_key"))}
    out["ok"] = all(out[k]["ok"] for k in ("ffmpeg", "ffprobe", "whisper", "yt_dlp"))
    return out
