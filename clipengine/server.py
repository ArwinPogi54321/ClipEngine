"""FastAPI backend: REST + Server-Sent Events + the built React UI."""
from __future__ import annotations

import asyncio
import hashlib
import os
import re
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, accounts, db, events, health
from .config import get_settings, masked, update_settings
from .engine import downloader, pipeline
from .jobs import JOBS, Job
from .paths import assets_dir, data_dir, frontend_dist, output_dir, uploads_dir
from .radar.adapters import BUILTIN, adapter_catalog
from .radar.fetch import Blocked
from .radar.models import Campaign, classify_type, extract_tags, norm_platforms, parse_cpm, parse_followers, parse_money
from .radar.monitor import MONITOR, evaluate_dict


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not os.getenv("CLIPENGINE_NO_RADAR"):
        MONITOR.start()
    yield
    MONITOR.stop()


app = FastAPI(title="ClipEngine", version=__version__, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------ meta
@app.get("/api/ping")
def ping() -> Dict[str, Any]:
    return {"ok": True, "version": __version__, "time": time.time()}


# ------------------------------------------------------------------ downloads (YouTube sign-in)
def _cookie_file() -> Path:
    return data_dir() / "youtube_cookies.txt"


def _cookie_summary(text: str) -> Dict[str, Any]:
    rows = [ln.split("\t") for ln in text.splitlines()
            if ln.strip() and (not ln.startswith("#") or ln.startswith("#HttpOnly_"))]
    rows = [r for r in rows if len(r) == 7]
    domains = {r[0].replace("#HttpOnly_", "").lstrip(".").lower() for r in rows}
    yt = any(d.endswith(("youtube.com", "google.com")) for d in domains)
    signed_in = any(r[5] in ("SAPISID", "__Secure-3PAPISID", "LOGIN_INFO", "SID") for r in rows
                    if r[0].replace("#HttpOnly_", "").lstrip(".").lower().endswith(("youtube.com", "google.com")))
    return {"cookies": len(rows), "youtube": yt, "signed_in": signed_in}


@app.get("/api/download/sign-in")
def sign_in_status() -> Dict[str, Any]:
    cfg = get_settings().get("download", {})
    out: Dict[str, Any] = {"method": downloader.sign_in_method(cfg), "browsers": list(downloader.BROWSERS),
                           "cookies_file": cfg.get("cookies_file") or "",
                           "cookies_from_browser": cfg.get("cookies_from_browser") or ""}
    f = cfg.get("cookies_file") or ""
    if f and os.path.isfile(f):
        out.update(_cookie_summary(Path(f).read_text(encoding="utf-8", errors="replace")))
    return out


@app.post("/api/download/cookies")
async def upload_cookies(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw = await file.read()
    if len(raw) > 5_000_000:
        raise HTTPException(400, "That file is too big to be a cookies.txt export")
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
    info = _cookie_summary(text)
    if not info["cookies"]:
        raise HTTPException(400, "Not a cookies.txt file. Export it in Netscape format "
                                 "(e.g. with the 'Get cookies.txt LOCALLY' extension) while signed in to YouTube.")
    if not info["youtube"]:
        raise HTTPException(400, "This cookies.txt has no youtube.com cookies. Export it while on youtube.com.")
    if not text.startswith("# Netscape HTTP Cookie File"):
        text = "# Netscape HTTP Cookie File\n" + text  # yt-dlp's loader requires the header line
    dest = _cookie_file()
    dest.write_text(text, encoding="utf-8")
    update_settings({"download": {"cookies_file": str(dest)}})
    return sign_in_status()


@app.delete("/api/download/cookies")
def delete_cookies() -> Dict[str, Any]:
    f = _cookie_file()
    if f.exists():
        f.unlink()
    update_settings({"download": {"cookies_file": ""}})
    return sign_in_status()


@app.post("/api/download/check")
def check_download(body: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    url = str(body.get("url") or "").strip()
    if not downloader.is_url(url):
        raise HTTPException(422, "Paste a video URL to check")
    return downloader.check_access(url)


@app.get("/api/health")
def get_health(deep: bool = False) -> Dict[str, Any]:
    return health.check(deep=deep)


@app.get("/api/settings")
def get_settings_api() -> Dict[str, Any]:
    return masked(get_settings())


@app.put("/api/settings")
def put_settings(patch: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    before = get_settings()["radar"]["filters"]
    s = update_settings(patch)
    if s["radar"]["filters"] != before:
        db.reevaluate_all(lambda d: evaluate_dict(d, s["radar"]["filters"]))
        events.publish("radar.filters_changed", {})
    return masked(s)


# ------------------------------------------------------------------ events (SSE)
@app.get("/api/events")
async def sse(request: Request):
    q = events.subscribe()

    async def gen():
        try:
            yield "retry: 3000\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    evt = await asyncio.wait_for(q.get(), timeout=15)
                    yield events.sse_format(evt)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            events.unsubscribe(q)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ------------------------------------------------------------------ studio
@app.post("/api/studio/upload")
async def upload(file: UploadFile = File(...)) -> Dict[str, Any]:
    name = re.sub(r"[^\w.\- ]+", "_", Path(file.filename or "upload.mp4").name)[:120] or "upload.mp4"
    dest = uploads_dir() / f"{int(time.time())}_{name}"
    with open(dest, "wb") as f:
        while True:
            chunk = await file.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    return {"path": str(dest), "name": name, "size": dest.stat().st_size}


@app.post("/api/studio/analyze")
def analyze(body: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    source = (body.get("source") or "").strip()
    if not source:
        raise HTTPException(400, "source is required (URL, file path or uploaded path)")
    brief = body.get("brief") or ""
    if body.get("preset_id"):
        p = db.get_preset(body["preset_id"])
        if p and not brief:
            brief = p.get("brief") or ""

    def work(job: Job):
        proj = pipeline.analyze(source, num_clips=body.get("num_clips"), provider=body.get("provider") or None,
                                brief=brief, language=body.get("language") or None, min_s=body.get("min_s"),
                                max_s=body.get("max_s"), progress=job.set_progress, log=job.log, cancel=job.cancel_event)
        return project_public(proj)

    job = JOBS.submit("analyze", f"Analyze {source[-60:]}", work, {"source": source})
    return {"job_id": job.id}


def project_public(p: Dict[str, Any]) -> Dict[str, Any]:
    t = p.get("transcript") or {}
    return {k: p.get(k) for k in ("id", "title", "source", "duration", "media", "provider", "provider_error",
                                  "highlights", "brief", "created_at", "facecam_box", "facecam_box_auto")} | {
        "word_count": len(t.get("words") or []), "language": t.get("language"),
        "segments": [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in t.get("segments", [])],
        "source_url": f"/api/projects/{p['id']}/source"}


@app.get("/api/projects")
def projects() -> List[Dict[str, Any]]:
    return pipeline.list_projects()


@app.get("/api/projects/{pid}")
def project(pid: str) -> Dict[str, Any]:
    try:
        return project_public(pipeline.load_project(pid))
    except FileNotFoundError:
        raise HTTPException(404, "project not found")


@app.get("/api/projects/{pid}/source")
def project_source(pid: str):
    try:
        p = pipeline.load_project(pid)
    except FileNotFoundError:
        raise HTTPException(404, "project not found")
    if not os.path.exists(p["source_path"]):
        raise HTTPException(404, "source file missing")
    return FileResponse(p["source_path"], media_type="video/mp4")


def _load_or_404(pid: str) -> Dict[str, Any]:
    try:
        return pipeline.load_project(pid)
    except FileNotFoundError:
        raise HTTPException(404, "project not found")


def _norm_box(box: Any) -> Optional[List[float]]:
    """Facecam rectangle as normalised corners [x0, y0, x1, y1] (what layout.analyze expects)."""
    if box is None:
        return None
    try:
        x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in box)
    except (TypeError, ValueError):
        raise HTTPException(400, "box must be [x0, y0, x1, y1] in 0..1 of the source frame")
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    if x1 - x0 < 0.02 or y1 - y0 < 0.02:
        raise HTTPException(400, "facecam box is too small")
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


@app.put("/api/projects/{pid}/facecam")
def set_facecam(pid: str, body: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    """'Draw Facecam Box Once per VOD': normalised corners [x0, y0, x1, y1] of the webcam overlay (null clears)."""
    p = _load_or_404(pid)
    p["facecam_box"] = _norm_box(body.get("box"))
    pipeline.save_project(p)
    return {"ok": True, "facecam_box": p["facecam_box"]}


@app.get("/api/projects/{pid}/frame")
def project_frame(pid: str, t: float = 0.0, w: int = 960):
    """One JPEG frame of the source (for drawing the facecam box / scene thumbnails)."""
    from . import ffmpeg_utils as ff
    p = _load_or_404(pid)
    if not os.path.exists(p["source_path"]):
        raise HTTPException(404, "source file missing")
    w = max(160, min(1920, int(w)))
    t = max(0.0, min(float(t), float(p.get("duration") or t)))
    cmd = [ff.ffmpeg(), "-v", "error", "-ss", f"{t:.3f}", "-i", p["source_path"], "-frames:v", "1",
           "-vf", f"scale={w}:-2", "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "4", "pipe:1"]
    r = subprocess.run(cmd, capture_output=True, timeout=30)
    if r.returncode != 0 or not r.stdout:
        raise HTTPException(500, "could not extract frame")
    from fastapi.responses import Response
    return Response(r.stdout, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/projects/{pid}/words")
def project_words(pid: str, start: float, end: float) -> Dict[str, Any]:
    """Normalised caption words for a clip window + nearby sentence boundaries (trim snapping)."""
    from .engine import highlights as hl_mod, playbook
    from .engine.subtitles import normalize_tokens
    p = _load_or_404(pid)
    words = (p.get("transcript") or {}).get("words") or []
    corr = playbook.section("vocabulary").get("corrections") or {}
    win = normalize_tokens([w for w in words if start - 0.05 <= w["start"] < end], corr)
    return {"words": [{"start": round(w["start"], 3), "end": round(w["end"], 3), "word": w["word"],
                       "prob": round(float(w.get("prob", 1.0)), 3)} for w in win],
            "sentences": hl_mod.snap_points(p.get("transcript") or {}, start, end, margin=45.0)}


@app.post("/api/projects/{pid}/framing")
def project_framing(pid: str, body: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    """Scene-by-scene framing plan for a clip (what Auto picks), for the per-scene override UI."""
    from .engine import layout as layout_mod
    p = _load_or_404(pid)
    start, end = float(body.get("start_time", 0)), float(body.get("end_time", 0))
    if end <= start or end - start > 180:
        raise HTTPException(400, "bad clip window")
    media = p.get("media") or {}
    plan = layout_mod.analyze(p["source_path"], start, end, int(media.get("width") or 1920), int(media.get("height") or 1080),
                              facecam_box=p.get("facecam_box"), force_mode=body.get("layout") or "auto",
                              overrides=body.get("scene_overrides") or {}, log=lambda *_: None)
    if plan.get("cam_box_norm") and not p.get("facecam_box_auto"):
        p["facecam_box_auto"] = plan["cam_box_norm"]
        pipeline.save_project(p)
    scenes = [{"index": i, "t0": round(start + sc["t0"], 2), "t1": round(start + sc["t1"], 2), "mode": sc["mode"],
               "auto_mode": sc.get("auto_mode", sc["mode"]), "live_faces": sc.get("live_faces", 0)}
              for i, sc in enumerate(plan["scenes"])]
    return {"scenes": scenes, "cam_box_norm": plan.get("cam_box_norm"), "detector": plan.get("detector")}


@app.post("/api/studio/render")
def render(body: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    try:
        proj = pipeline.load_project(body["project_id"])
    except (KeyError, FileNotFoundError):
        raise HTTPException(404, "project not found")
    clips = body.get("clips") or []
    if not clips:
        raise HTTPException(400, "no clips selected")
    preset = db.get_preset(body["preset_id"]) if body.get("preset_id") else None
    job_ids = []
    for clip in clips:
        if float(clip.get("end_time", 0)) <= float(clip.get("start_time", 0)):
            raise HTTPException(400, "clip end must be after start")

        def work(job: Job, clip=clip):
            r = pipeline.render_from_project(proj, clip, preset=preset, layout=clip.get("layout") or body.get("layout"),
                                             subtitles={**(body.get("subtitles") or {}), **(clip.get("subtitles") or {})},
                                             render_opts=body.get("render"),
                                             progress=job.set_progress, log=job.log, cancel=job.cancel_event)
            rec = db.add_clip(proj["id"], r["path"], {"metadata": r["metadata"], "probe": r["probe"],
                                                     "meta_path": r["meta_path"], "txt_path": r["txt_path"],
                                                     "project_title": proj.get("title"),
                                                     "preset": (preset or {}).get("name")})
            events.publish("clip.created", {"id": rec["id"]})
            return {"clip_id": rec["id"], "path": r["path"], "metadata": r["metadata"], "probe": r["probe"],
                    "url": f"/media/clips/{rec['id']}"}

        title = clip.get("hook_text") or clip.get("title") or "clip"
        job = JOBS.submit("render", f"Render: {title[:60]}", work, {"project_id": proj["id"]})
        job_ids.append(job.id)
    return {"job_ids": job_ids}


# ------------------------------------------------------------------ jobs
@app.get("/api/jobs")
def jobs() -> List[Dict[str, Any]]:
    return JOBS.list()


@app.get("/api/jobs/{jid}")
def job(jid: str) -> Dict[str, Any]:
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404, "job not found")
    return j.detail()


@app.post("/api/jobs/{jid}/cancel")
def cancel(jid: str) -> Dict[str, Any]:
    return {"cancelled": JOBS.cancel(jid)}


# ------------------------------------------------------------------ library
@app.get("/api/clips")
def clips() -> List[Dict[str, Any]]:
    out = db.list_clips()
    for c in out:
        c["url"] = f"/media/clips/{c['id']}"
    return out


@app.get("/media/clips/{cid}")
def clip_media(cid: str):
    c = db.get_clip(cid)
    if not c or not os.path.exists(c["path"]):
        raise HTTPException(404, "clip not found")
    return FileResponse(c["path"], media_type="video/mp4", filename=Path(c["path"]).name)


@app.post("/api/clips/{cid}/open-folder")
def open_folder(cid: str) -> Dict[str, Any]:
    c = db.get_clip(cid)
    if not c:
        raise HTTPException(404, "clip not found")
    path = Path(c["path"])
    try:
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select,", str(path)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path.parent)])
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"could not open folder: {e}")
    return {"ok": True, "folder": str(path.parent)}


@app.delete("/api/clips/{cid}")
def delete_clip(cid: str, delete_files: bool = False) -> Dict[str, Any]:
    c = db.get_clip(cid)
    if not c:
        raise HTTPException(404, "clip not found")
    if delete_files:
        for k in ("path", "meta_path", "txt_path"):
            p = c.get(k)
            if p and os.path.exists(p) and Path(p).resolve().is_relative_to(output_dir().resolve()):
                os.remove(p)
    db.delete_clip(cid)
    return {"ok": True}


# ------------------------------------------------------------------ presets
@app.get("/api/presets")
def presets() -> List[Dict[str, Any]]:
    return db.list_presets()


def _preset_defaults(p: Dict[str, Any]) -> Dict[str, Any]:
    p.setdefault("name", "New preset")
    p.setdefault("watermark", {"path": "", "position": "top-right", "opacity": 0.85, "scale": 0.2})
    p.setdefault("required_hashtags", [])
    p.setdefault("required_mentions", [])
    p.setdefault("extra_hashtags", [])
    p.setdefault("disclosure", {"enabled": False, "text": "Paid partnership", "hashtag": "#ad", "overlay": True})
    p.setdefault("cta", "Follow for more")
    p.setdefault("layout", None)
    return p


@app.post("/api/presets")
def create_preset(body: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    body.pop("id", None)
    return db.save_preset(_preset_defaults(body))


@app.put("/api/presets/{pid}")
def update_preset(pid: str, body: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    old = db.get_preset(pid)
    if not old:
        raise HTTPException(404, "preset not found")
    return db.save_preset({**old, **body, "id": pid})


@app.delete("/api/presets/{pid}")
def remove_preset(pid: str) -> Dict[str, Any]:
    db.delete_preset(pid)
    return {"ok": True}


@app.post("/api/presets/{pid}/watermark")
async def upload_watermark(pid: str, file: UploadFile = File(...)) -> Dict[str, Any]:
    p = db.get_preset(pid)
    if not p:
        raise HTTPException(404, "preset not found")
    ext = Path(file.filename or "logo.png").suffix.lower()
    if ext not in (".png", ".webp", ".jpg", ".jpeg"):
        raise HTTPException(400, "watermark must be PNG/WebP/JPG")
    dest = assets_dir() / f"wm_{pid}{ext}"
    dest.write_bytes(await file.read())
    p["watermark"] = {**(p.get("watermark") or {}), "path": str(dest)}
    return db.save_preset(p)


@app.get("/api/presets/{pid}/watermark")
def get_watermark(pid: str):
    p = db.get_preset(pid)
    path = ((p or {}).get("watermark") or {}).get("path")
    if not path or not os.path.exists(path):
        raise HTTPException(404, "no watermark")
    return FileResponse(path)


@app.post("/api/presets/from-campaign")
def preset_from_campaign(body: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    c = db.get_campaign(body.get("key", ""))
    if not c:
        raise HTTPException(404, "campaign not found")
    existing = next((p for p in db.list_presets() if p.get("campaign_id") == c["key"]), None)
    if existing:
        return existing
    disclosure_needed = bool(c.get("disclosure_required")) or any(
        t.lower() in ("#ad", "#sponsored", "#partner") or "partner" in t.lower() for t in c.get("hashtags") or [])
    return db.save_preset(_preset_defaults({
        "name": c.get("title") or "Campaign",
        "campaign_id": c["key"], "campaign_url": c.get("url"), "source": c.get("source"),
        "cpm": c.get("cpm"), "brief": (c.get("description") or "")[:4000], "platforms": c.get("platforms") or [],
        "required_hashtags": c.get("hashtags") or [], "required_mentions": c.get("required_mentions") or [],
        "disclosure": {"enabled": disclosure_needed, "text": "Paid partnership", "hashtag": "#ad", "overlay": True},
        "budget_remaining": c.get("budget_remaining"),
    }))


# ------------------------------------------------------------------ accounts
def _account_call(fn, *args) -> Any:
    try:
        return fn(*args)
    except KeyError:
        raise HTTPException(404, "account not found")
    except accounts.AccountError as e:
        raise HTTPException(400, str(e))


@app.get("/api/accounts")
def list_accounts() -> Dict[str, Any]:
    return {"accounts": db.list_accounts(),
            "browsers": [{"id": b, "label": accounts.BROWSER_LABELS[b]} for b in accounts.installed_browsers()]}


@app.post("/api/accounts")
def create_account(body: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    return _account_call(accounts.create, body)


@app.put("/api/accounts/{aid}")
def update_account(aid: str, body: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    return _account_call(accounts.update, aid, body)


@app.delete("/api/accounts/{aid}")
def delete_account(aid: str) -> Dict[str, Any]:
    _account_call(accounts.delete, aid)
    return {"ok": True}


@app.post("/api/accounts/{aid}/open")
def open_account(aid: str, request: Request) -> Dict[str, Any]:
    """Open the account's own browser window. Starts a program, so only this app may ask for it."""
    if not accounts.is_local_request(request.headers.get("host"), request.headers.get("origin")):
        raise HTTPException(403, "Accounts can only be opened from ClipEngine on this PC")
    return _account_call(accounts.open_account, aid)


# ------------------------------------------------------------------ radar
@app.get("/api/radar/status")
def radar_status() -> Dict[str, Any]:
    return MONITOR.status() | {"interval_min": get_settings()["radar"]["poll_interval_min"],
                               "enabled": get_settings()["radar"]["enabled"]}


@app.post("/api/radar/refresh")
def radar_refresh(body: Optional[Dict[str, Any]] = Body(None)) -> Dict[str, Any]:
    only = (body or {}).get("only")
    if MONITOR.polling:
        return {"started": False, "reason": "poll already running"}
    threading.Thread(target=MONITOR.poll_once, kwargs={"only": only}, daemon=True).start()
    return {"started": True}


@app.get("/api/radar/adapters")
def radar_adapters() -> List[Dict[str, Any]]:
    st = db.adapter_statuses()
    return [a | {"status": st.get(a["name"])} for a in adapter_catalog(get_settings()["radar"])]


@app.post("/api/radar/sources")
def add_source(body: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    url = (body.get("url") or "").strip()
    if not re.match(r"^https?://", url):
        raise HTTPException(400, "url must start with http(s)://")
    src = {"id": hashlib.sha1(url.encode()).hexdigest()[:8], "url": url, "label": body.get("label") or url,
           "kind": body.get("kind") or "auto", "link_pattern": body.get("link_pattern") or "", "enabled": True}
    sources = [s for s in get_settings()["radar"]["custom_sources"] if s.get("id") != src["id"]] + [src]
    update_settings({"radar": {"custom_sources": sources}})
    return src


@app.delete("/api/radar/sources/{sid}")
def delete_source(sid: str) -> Dict[str, Any]:
    sources = [s for s in get_settings()["radar"]["custom_sources"] if s.get("id") != sid]
    update_settings({"radar": {"custom_sources": sources}})
    return {"ok": True}


@app.get("/api/campaigns")
def campaigns(eligible: bool = False, q: str = "", source: str = "", include_missing: bool = False) -> List[Dict[str, Any]]:
    return db.list_campaigns(eligible_only=eligible, q=q, source=source, include_missing=include_missing)


@app.get("/api/campaigns/{key:path}")
def campaign(key: str) -> Dict[str, Any]:
    c = db.get_campaign(key)
    if not c:
        raise HTTPException(404, "campaign not found")
    return c


@app.delete("/api/campaigns/{key:path}")
def remove_campaign(key: str) -> Dict[str, Any]:
    db.delete_campaign(key)
    return {"ok": True}


@app.post("/api/campaigns/import")
def import_campaign(body: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    """Manual import: a campaign URL and/or pasted brief text."""
    url = (body.get("url") or "").strip()
    brief = (body.get("brief") or "").strip()
    if not url and not brief:
        raise HTTPException(400, "Provide a campaign URL or paste the brief")
    camp: Optional[Campaign] = None
    note = ""
    if url and body.get("fetch", True):
        for cls in BUILTIN.values():
            a = cls()
            if a.handles(url):
                try:
                    camp = a.fetch_single(url)
                except Blocked as e:
                    note = f"site blocked automated fetch ({e}); imported from your brief"
                except Exception as e:  # noqa: BLE001
                    note = f"auto-fetch failed ({str(e)[:120]}); imported from your brief"
                break
    if camp is None:
        text = f"{body.get('title') or ''}\n{brief}"
        tags, mentions = extract_tags(brief)
        host = re.sub(r"^www\.", "", (url.split("//")[-1].split("/")[0])) if url else "manual"
        title = body.get("title") or (brief.splitlines()[0][:120] if brief else url)
        camp = Campaign(
            source="manual", external_id=hashlib.sha1((url or title).encode()).hexdigest()[:16], title=title, url=url,
            brand=body.get("brand") or host, description=brief,
            campaign_type=body.get("campaign_type") or classify_type(title, brief),
            cpm=float(body["cpm"]) if body.get("cpm") not in (None, "") else parse_cpm(text),
            budget_remaining=parse_money(body.get("budget")) if body.get("budget") else None,
            min_followers=int(body["min_followers"]) if body.get("min_followers") not in (None, "") else (parse_followers(text) or 0),
            application_required=bool(body.get("application_required", False)),
            status="active", platforms=norm_platforms(body.get("platforms") or re.findall(r"tiktok|instagram|reels|youtube|shorts", text, re.I)),
            hashtags=tags + [t if t.startswith("#") else "#" + t for t in body.get("hashtags") or []],
            required_mentions=mentions, disclosure_required=bool(re.search(r"#ad\b|#sponsored|paid partnership|disclos", text, re.I)),
            extra={"imported_from": url, "note": note},
        )
    d = camp.to_dict()
    ok, reasons = evaluate_dict(d)
    db.save_manual_campaign(d, ok, reasons)
    events.publish("campaign.imported", {"key": d["key"]})
    return db.get_campaign(d["key"]) | {"note": note}


@app.post("/api/notify/test")
def notify_test() -> Dict[str, Any]:
    from .radar import notify
    sample = [{"title": "Test campaign — ClipEngine ping works", "cpm": 1.5, "budget_remaining": 1200,
               "platforms": ["tiktok", "instagram"], "url": "http://127.0.0.1", "source": "test"}]
    events.publish("campaign.new", {"campaigns": [sample[0] | {"key": "test:ping"}], "source": "test", "test": True})
    return {"results": notify.send_all(sample, header="🔔 ClipEngine test ping", test=True)}


# ------------------------------------------------------------------ frontend
_dist = frontend_dist()
if (_dist / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(_dist / "assets")), name="assets")


@app.get("/{full_path:path}", include_in_schema=False)
def spa(full_path: str):
    if full_path.startswith(("api/", "media/")):
        raise HTTPException(404, "not found")
    target = (_dist / full_path).resolve()
    if full_path and target.is_file() and target.is_relative_to(_dist.resolve()):
        return FileResponse(target)
    index = _dist / "index.html"
    if index.exists():
        # hashed assets can be cached forever; the shell must not be, or rebuilds don't show up
        return FileResponse(index, headers={"Cache-Control": "no-cache"})
    return JSONResponse({"message": "ClipEngine API running. Frontend not built: cd frontend && npm install && npm run build"})


def main() -> None:
    import uvicorn
    s = get_settings()["server"]
    host = os.getenv("CLIPENGINE_HOST", s["host"])
    port = int(os.getenv("CLIPENGINE_PORT", s["port"]))
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}"
    print(f"\n  ClipEngine running at {url}  (Ctrl+C to stop)\n", flush=True)
    if os.getenv("CLIPENGINE_OPEN"):
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
