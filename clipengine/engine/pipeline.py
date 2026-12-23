"""Orchestration used by the CLI, the API job runner and the tests."""
from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .. import ffmpeg_utils as ff
from ..config import get_settings
from ..paths import output_dir, projects_dir
from . import downloader, highlights, transcriber
from .render import render_clip, safe_name

ProgressFn = Callable[[float, str], None]


def _noop(_p: float, _m: str) -> None:
    pass


def project_path(project_id: str) -> Path:
    return projects_dir() / project_id / "project.json"


def load_project(project_id: str) -> Dict:
    p = project_path(project_id)
    if not p.exists():
        raise FileNotFoundError(f"project {project_id} not found")
    return json.loads(p.read_text(encoding="utf-8"))


def save_project(project: Dict) -> None:
    p = project_path(project["id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(project, ensure_ascii=False), encoding="utf-8")


def list_projects() -> List[Dict]:
    out = []
    for p in sorted(projects_dir().glob("*/project.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append({k: d.get(k) for k in ("id", "title", "source", "created_at", "duration", "provider")}
                       | {"highlight_count": len(d.get("highlights", []))})
        except (OSError, json.JSONDecodeError):
            continue
    return out


def analyze(source: str, num_clips: Optional[int] = None, provider: Optional[str] = None, brief: str = "",
            language: Optional[str] = None, min_s: Optional[float] = None, max_s: Optional[float] = None,
            progress: ProgressFn = _noop, log: Callable[[str], None] = print,
            cancel: Optional[threading.Event] = None) -> Dict:
    """Download -> transcribe (word timestamps) -> highlight detection. Saves a project."""
    hcfg = get_settings()["highlights"]
    num_clips = int(num_clips or hcfg["num_clips"])
    min_s = float(min_s or hcfg["min_seconds"])
    max_s = float(max_s or hcfg["max_seconds"])
    target_s = float(hcfg.get("target_seconds", (min_s + max_s) / 2))
    target_s = min(max(target_s, min_s), max_s)

    t0 = time.time()
    progress(0.01, "Fetching source")
    path = downloader.fetch_source(source, progress=lambda p, m: progress(0.01 + 0.24 * p, m))
    if cancel is not None and cancel.is_set():
        raise ff.CancelledError("cancelled")
    info = ff.media_info(path)
    if not info["has_video"]:
        raise RuntimeError("Source has no video stream")
    log(f"[analyze] {path} {info['width']}x{info['height']} {info['duration']:.1f}s audio={info['has_audio']}")

    if info["has_audio"]:
        progress(0.26, "Transcribing (faster-whisper)")
        transcript = transcriber.transcribe(path, language=language,
                                            progress=lambda p, m: progress(0.26 + 0.5 * p, m), log=log)
    else:
        transcript = {"duration": info["duration"], "segments": [], "words": [], "language": None}
    if not transcript.get("duration"):
        transcript["duration"] = info["duration"]
    if cancel is not None and cancel.is_set():
        raise ff.CancelledError("cancelled")

    progress(0.8, "Finding highlights")
    hl = highlights.find_highlights(path, transcript, num_clips=num_clips, min_s=min_s, max_s=max_s,
                                    target_s=target_s, provider=provider, brief=brief, log=log)
    project = {
        "id": uuid.uuid4().hex[:12],
        "created_at": time.time(),
        "source": source,
        "source_path": path,
        "title": downloader.source_title(path),
        "creator": downloader.source_creator(path),
        "duration": info["duration"],
        "media": info,
        "transcript": transcript,
        "provider": hl["provider"],
        "provider_error": hl.get("error"),
        "highlights": hl["highlights"],
        "brief": brief,
    }
    save_project(project)
    mins = (time.time() - t0) / 60
    log(f"[analyze] done in {mins:.1f} min: {len(project['highlights'])} highlights ({hl['provider']}). "
        "Open it in Clipping Studio -> 'Open recent project' to review and render.")
    progress(1.0, f"Found {len(project['highlights'])} highlights ({hl['provider']})")
    return project


def render_from_project(project: Dict, clip: Dict, preset: Optional[Dict] = None, layout: Optional[str] = None,
                        subtitles: Optional[Dict] = None, render_opts: Optional[Dict] = None,
                        progress: ProgressFn = _noop, log: Callable[[str], None] = print,
                        cancel: Optional[threading.Event] = None, out_dir: Optional[str] = None) -> Dict:
    out = Path(out_dir) if out_dir else output_dir() / f"{safe_name(project.get('title') or 'project', 32)}_{project['id']}"
    idx = len(list(out.glob("*.mp4"))) + 1 if out.exists() else 1
    name = clip.get("name") or f"{idx:02d}_{safe_name(clip.get('hook_text') or clip.get('title') or 'clip', 40)}"
    words = clip.get("words") or project.get("transcript", {}).get("words", [])
    spec = {
        "source_path": project["source_path"],
        "start": clip["start_time"], "end": clip["end_time"],
        "title": clip.get("title", ""), "hook_text": clip.get("hook_text", clip.get("hook_title", "")),
        "score": clip.get("score"), "reason": clip.get("virality_reason", ""), "virality": clip.get("virality"),
        "words": words,
        "words_edited": bool(clip.get("words")),   # hand-fixed captions are never re-heard over
        "creator": clip.get("creator") or project.get("creator") or downloader.source_creator(project["source_path"]),
        "layout": layout or clip.get("layout"), "subtitles": subtitles or {}, "render": render_opts or {},
        "preset": preset or {}, "out_dir": str(out), "name": name,
        # user-drawn webcam box (once per VOD) wins over the auto-detected one
        "facecam_box": clip.get("facecam_box") or project.get("facecam_box"),
        "scene_overrides": clip.get("scene_overrides") or {},
        "cuts": clip.get("cuts") or [],
        "holds": clip.get("holds") or [],
        "rehear": clip.get("rehear", True),               # False: captions from the transcript only (crowd noise)
        "end_beat": clip.get("end_beat") or "",          # "black": freeze + cut to black (the stream died)
        "hook_seconds": clip.get("hook_seconds"),        # how long the hook banner stays up
        "corrections": clip.get("corrections") or {},   # this clip's word fixes ("moderates" -> "monitors")
    }
    result = render_clip(spec, progress=progress, cancel=cancel, log=log)
    if result.get("cam_box_norm") and not project.get("facecam_box_auto"):
        try:  # remember the detected webcam for later clips / the UI
            p = load_project(project["id"])
            p["facecam_box_auto"] = result["cam_box_norm"]
            save_project(p)
        except (FileNotFoundError, OSError, KeyError):
            pass
    return result
