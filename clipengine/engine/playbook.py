"""Runtime access to config/viral_playbook.json (with safe built-in defaults)."""
from __future__ import annotations

import copy
import json
import threading
from typing import Any, Dict

from ..paths import ROOT

_PATH = ROOT / "config" / "viral_playbook.json"
_LOCK = threading.Lock()
_CACHE: Dict[str, Any] | None = None
_MTIME = 0.0

DEFAULTS: Dict[str, Any] = {
    "safe_zones": {"top_forbidden_pct": 12, "bottom_dead_zone_pct": 78, "right_rail_pct": 86, "left_margin_pct": 6},
    "layouts": {
        "pip_split": {"facecam_pane_pct": 38, "face_center_in_pane_pct": 46, "face_height_in_pane_pct": 34,
                      "max_facecam_upscale": 5.0, "content_aspect": 4 / 3, "caption_center_pct": 42.5, "hook_center_pct": 49.5},
        "speaker": {"eye_line_pct": [28, 38], "target_face_center_pct": 36, "target_face_height_pct": 20, "max_zoom": 2.0,
                    "caption_gap_below_chin_pct": 4, "caption_preferred_center_pct": [64, 74], "deadzone_x": 0.05, "deadzone_y": 0.06},
        "multi": {"split_pct": 50, "face_center_in_pane_pct": 44, "caption_gap_above_seam_px": 16, "max_faces_for_split": 2},
        "screen": {"content_aspect": 4 / 3, "content_top_pct": 20, "caption_center_pct": 72},
        "scene_detection": {"threshold": 0.42, "min_scene_s": 1.2, "sample_fps": 5},
        "pip_detection": {"max_face_width_frac": 0.07, "min_presence": 0.55, "max_position_std": 0.025,
                          "box_face_width_mult": 5.0, "box_aspect": 16 / 9},
    },
    "captions": {"min_words": 2, "max_words": 4, "default_words": 3, "max_chars": 16, "max_text_width_pct": 76,
                 "font": "Arial Black", "font_size": 80, "min_font_size": 58, "uppercase": True,
                 "primary_color": "#FFFFFF", "highlight_color": "#FFE135", "outline_color": "#000000",
                 "outline": 6, "shadow": 3, "pop": True, "max_gap_s": 0.6, "hook_font_size": 56},
    "selection": {"min_seconds": 15, "max_seconds": 58, "sweet_spot_seconds": [18, 45], "target_seconds": 32,
                  "candidates": [12, 20], "max_internal_silence_s": 0.45, "dedupe_similarity": 0.34,
                  "pillars": {}, "weak_openers": [], "hook_patterns": [], "low_value_patterns": []},
    "prosody": {"spike_db": 8.0, "burst_z": 1.8, "burst_min_s": 0.5, "pause_s": 1.0, "rapid_wps": 4.2},
    "rubric": {"opening_hook": 25, "viral_pillar": 25, "audio_energy": 15, "narrative_payoff": 15, "pacing_density": 10,
               "visual_framing": 10, "triage": {"ready": 80, "quick_fix": 60}},
    "vocabulary": {"terms": [], "corrections": {}},
}


def _merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def get() -> Dict[str, Any]:
    """The playbook, re-read automatically when the JSON file changes."""
    global _CACHE, _MTIME
    with _LOCK:
        try:
            mt = _PATH.stat().st_mtime
        except OSError:
            mt = 0.0
        if _CACHE is None or mt != _MTIME:
            data: Dict[str, Any] = {}
            if mt:
                try:
                    data = json.loads(_PATH.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    data = {}
            _CACHE, _MTIME = _merge(DEFAULTS, data), mt
        return copy.deepcopy(_CACHE)


def section(name: str) -> Dict[str, Any]:
    return get().get(name, {})
