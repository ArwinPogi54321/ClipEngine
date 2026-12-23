"""Settings: defaults <- .env <- data/settings.json (written by the UI).

`get_settings()` returns a plain nested dict so it serialises straight to the
API. `update_settings()` deep-merges a patch and persists it.
"""
from __future__ import annotations

import copy
import json
import os
import threading
from typing import Any, Dict

from dotenv import load_dotenv

from .paths import ROOT, data_dir

load_dotenv(ROOT / ".env")

_LOCK = threading.RLock()
_CACHE: Dict[str, Any] | None = None

SECRET_KEYS = {
    ("llm", "openai_api_key"),
    ("llm", "gemini_api_key"),
    ("notifications", "discord_webhook_url"),
    ("notifications", "telegram_bot_token"),
}


def _env(name: str, default: Any = "") -> Any:
    v = os.getenv(name)
    return default if v is None or v == "" else v


def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None or v == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def defaults() -> Dict[str, Any]:
    return {
        "llm": {
            # ollama | openai | gemini | heuristic | auto
            "provider": _env("LLM_PROVIDER", "auto"),
            "ollama_url": _env("OLLAMA_URL", "http://localhost:11434"),
            "ollama_model": _env("OLLAMA_MODEL", "qwen2.5:7b"),
            "openai_api_key": _env("OPENAI_API_KEY", ""),
            "openai_model": _env("OPENAI_MODEL", "gpt-4o-mini"),
            "openai_base_url": _env("OPENAI_BASE_URL", ""),
            "gemini_api_key": _env("GEMINI_API_KEY", ""),
            "gemini_model": _env("GEMINI_MODEL", "gemini-2.5-flash"),
            "timeout_s": int(_env("LLM_TIMEOUT_S", 300)),
        },
        "whisper": {
            "model": _env("WHISPER_MODEL", "auto"),  # auto -> small (GPU) / base (CPU)
            "device": _env("WHISPER_DEVICE", "auto"),  # auto | cuda | cpu
            "compute_type": _env("WHISPER_COMPUTE_TYPE", "auto"),
            "language": _env("WHISPER_LANGUAGE", ""),
            "vad_filter": _env_bool("WHISPER_VAD", True),
        },
        "render": {
            "fps": int(_env("RENDER_FPS", 30)),
            "encoder": _env("RENDER_ENCODER", "auto"),  # auto | libx264 | h264_nvenc
            "crf": int(_env("RENDER_CRF", 20)),
            "audio_bitrate": "192k",
            "loudnorm": True,
            "target_lufs": -14.0,
            "trim_silence": True,
            "max_silence_s": 0.3,
            "silence_pad_s": 0.08,
            "layout": "auto",  # auto (scene-aware) | pip-split | speaker-crop | multi-split | blurred-bg-fit
            "verify": True,  # post-render guard: face visible, zero caption/face overlap, no dead air
            "hook_banner": True,
            "hook_seconds": 3.0,
        },
        "subtitles": {
            "enabled": True,
            "font": _env("SUBTITLE_FONT", "Arial Black"),
            "font_size": 80,
            "primary_color": "#FFFFFF",
            "highlight_color": "#FFE135",
            "outline_color": "#000000",
            "outline": 6,
            "shadow": 3,
            "uppercase": True,
            "max_words": 3,
            "max_chars": 16,
            "position_pct": "auto",  # "auto" = face/seam-aware per scene, or a fixed % of height
            "pop": True,
        },
        "download": {
            # YouTube sign-in for age-restricted / members-only / private videos.
            # cookies_file wins over cookies_from_browser when both are set.
            "cookies_from_browser": _env("YTDLP_COOKIES_FROM_BROWSER", ""),  # "" | firefox | chrome | edge | brave | ...
            "cookies_file": _env("YTDLP_COOKIES_FILE", ""),
        },
        "highlights": {
            "min_seconds": 15,
            "max_seconds": 58,
            "target_seconds": 32,
            "num_clips": 3,
        },
        "radar": {
            "enabled": _env_bool("RADAR_ENABLED", True),
            "poll_interval_min": int(_env("RADAR_POLL_MIN", 10)),
            "use_browser_fallback": True,
            "enrich_details": True,
            "baseline_silent": True,
            "adapters": {
                "contentrewards": True,
                "vyro": True,
                "promotefun": True,
                "clipster": True,
                "clippingnet": True,
            },
            "custom_sources": [],
            "filters": {
                "max_min_followers": 0,
                "require_no_application": True,
                "campaign_types": ["clipping"],
                "require_budget": True,
                "require_active": True,
                "min_cpm": 0.0,
                "platforms": [],
                "keywords": [],
                "exclude_keywords": [],
                "treat_unknown_as_pass": True,
            },
        },
        "notifications": {
            "ui_sound": True,
            "desktop": _env_bool("NOTIFY_DESKTOP", True),
            "discord_enabled": False,
            "discord_webhook_url": _env("DISCORD_WEBHOOK_URL", ""),
            "telegram_enabled": False,
            "telegram_bot_token": _env("TELEGRAM_BOT_TOKEN", ""),
            "telegram_chat_id": _env("TELEGRAM_CHAT_ID", ""),
        },
        "server": {
            "host": _env("CLIPENGINE_HOST", "127.0.0.1"),
            "port": int(_env("CLIPENGINE_PORT", 8765)),
        },
    }


def _settings_path():
    return data_dir() / "settings.json"


def deep_merge(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (patch or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def get_settings() -> Dict[str, Any]:
    global _CACHE
    with _LOCK:
        if _CACHE is None:
            stored: Dict[str, Any] = {}
            p = _settings_path()
            if p.exists():
                try:
                    stored = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    stored = {}
            _CACHE = deep_merge(defaults(), stored)
        return copy.deepcopy(_CACHE)


def update_settings(patch: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merge `patch` into the stored settings. Masked secrets are ignored."""
    global _CACHE
    with _LOCK:
        patch = copy.deepcopy(patch or {})
        for section, key in SECRET_KEYS:
            val = (patch.get(section) or {}).get(key)
            if isinstance(val, str) and val.startswith("••••"):
                patch[section].pop(key, None)
        p = _settings_path()
        stored: Dict[str, Any] = {}
        if p.exists():
            try:
                stored = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                stored = {}
        stored = deep_merge(stored, patch)
        p.write_text(json.dumps(stored, indent=2), encoding="utf-8")
        _CACHE = None
        return get_settings()


def reset_cache() -> None:
    global _CACHE
    with _LOCK:
        _CACHE = None


def masked(settings: Dict[str, Any]) -> Dict[str, Any]:
    """Copy of settings safe to send to the UI (secrets shown as ••••last4)."""
    s = copy.deepcopy(settings)
    for section, key in SECRET_KEYS:
        v = (s.get(section) or {}).get(key) or ""
        if v:
            s[section][key] = "••••" + v[-4:]
    return s
