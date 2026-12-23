"""Source ingestion: YouTube (and any yt-dlp site), direct video links, local
files and local folders. Always returns local file paths."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path
from typing import Callable, List, Optional
from urllib.parse import unquote, urlparse

import requests

from ..paths import downloads_dir

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".flv", ".ts", ".wmv"}
DIRECT_EXTS = VIDEO_EXTS | {".m3u8"}

ProgressFn = Callable[[float, str], None]


def _noop(_p: float, _m: str) -> None:
    pass


def is_url(s: str) -> bool:
    return urlparse(s.strip()).scheme in ("http", "https")


def resolve_local(source: str) -> Optional[str]:
    s = source.strip().strip('"')
    parsed = urlparse(s)
    if parsed.scheme == "file":
        s = unquote(parsed.path)
        if re.match(r"^/[A-Za-z]:", s):
            s = s[1:]
    if parsed.scheme in ("http", "https"):
        return None
    p = Path(s).expanduser()
    if p.exists():
        return str(p.resolve())
    return None


def list_folder_videos(folder: str) -> List[str]:
    p = Path(folder)
    return sorted(str(f.resolve()) for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTS)


def _cache_key(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def _download_direct(url: str, progress: ProgressFn) -> str:
    ext = Path(urlparse(url).path).suffix.lower() or ".mp4"
    out = downloads_dir() / f"direct_{_cache_key(url)}{ext}"
    if out.exists() and out.stat().st_size > 0:
        progress(1.0, "Using cached download")
        return str(out)
    tmp = out.with_suffix(out.suffix + ".part")
    with requests.get(url, stream=True, timeout=30, headers={"User-Agent": "Mozilla/5.0 ClipEngine"}) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    progress(done / total, f"Downloading {done >> 20} / {total >> 20} MB")
    tmp.replace(out)
    return str(out)


BROWSERS = ("firefox", "chrome", "edge", "brave", "opera", "vivaldi", "chromium", "safari", "whale")


class SourceUnavailable(RuntimeError):
    """The site refused the video; the message says what the user can do about it."""


def cookie_opts(cfg: Optional[dict] = None) -> dict:
    """yt-dlp options for signing in as the user, from Settings -> Downloads."""
    if cfg is None:
        from ..config import get_settings
        cfg = get_settings().get("download", {})
    path = (cfg.get("cookies_file") or "").strip().strip('"')
    if path:
        if not os.path.isfile(path):
            raise SourceUnavailable(f"The cookies file set in Settings -> Downloads no longer exists: {path}. "
                                    "Upload it again or remove it.")
        return {"cookiefile": path}
    browser = (cfg.get("cookies_from_browser") or "").strip().lower()
    if browser:
        if browser not in BROWSERS:
            raise SourceUnavailable(f"Unknown browser '{browser}' in Settings -> Downloads.")
        return {"cookiesfrombrowser": (browser,)}
    return {}


def sign_in_method(cfg: Optional[dict] = None) -> str:
    try:
        o = cookie_opts(cfg)
    except SourceUnavailable:
        return "broken"
    if "cookiefile" in o:
        return "cookies.txt"
    if "cookiesfrombrowser" in o:
        return f"{o['cookiesfrombrowser'][0]} login"
    return "none"


_HINT = ("Open Settings -> Downloads and either upload a cookies.txt exported from a browser where you're "
         "signed in to YouTube, or pick a browser to borrow the login from.")


def explain_ytdlp_error(msg: str, signed_in: bool) -> str:
    """Turn yt-dlp's error into one sentence the user can act on."""
    m = re.sub(r"\x1b\[[0-9;]*m", "", msg)
    low = m.lower()
    if "could not copy" in low and "cookie" in low:
        return ("Couldn't read the browser's cookies because the browser has them locked. Close that browser "
                "completely and try again, or use a cookies.txt file instead.")
    if "dpapi" in low or "app-bound" in low or ("decrypt" in low and "cookie" in low):
        return ("This browser encrypts its cookies so other programs can't read them (recent Chrome/Edge on "
                "Windows do this). Use Firefox, or export a cookies.txt file and upload it in Settings -> Downloads.")
    if "could not find" in low and "cookies database" in low:
        return "That browser isn't installed or has no profile on this PC. Pick another one in Settings -> Downloads."
    if "confirm your age" in low or "age-restricted" in low or "inappropriate for some users" in low:
        if signed_in:
            return ("YouTube still asks to confirm age. The account in your cookies must be signed in and "
                    "age-verified; re-export fresh cookies (they expire) and upload them again.")
        return "This video is age-restricted, so YouTube only serves it to a signed-in account. " + _HINT
    if "members-only" in low or "join this channel" in low:
        return "This video is for channel members only. Sign in with a member account. " + _HINT
    if "private video" in low:
        return "This video is private. Only an account it was shared with can download it. " + _HINT
    if "not a bot" in low:
        return "YouTube is rate-limiting this connection right now. Wait a while and try again."
    if "video unavailable" in low:
        return "YouTube says this video is unavailable (removed, region-locked or a bad link)."
    return m.replace("ERROR: ", "").strip()


class _SilentLogger:
    """yt-dlp prints errors even with quiet=True; the caller reports them instead."""
    def debug(self, msg):
        pass

    warning = info = error = debug


def check_access(url: str) -> dict:
    """Ask the site about a video without downloading it, using the current sign-in settings."""
    import yt_dlp  # type: ignore
    method = sign_in_method()
    try:
        opts = {"quiet": True, "no_warnings": True, "noplaylist": True, "skip_download": True,
                "logger": _SilentLogger(), **cookie_opts()}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False, process=False) or {}
    except SourceUnavailable as e:
        return {"ok": False, "sign_in": method, "error": str(e)}
    except Exception as e:  # noqa: BLE001 - every yt-dlp failure is reported, not raised
        return {"ok": False, "sign_in": method, "error": explain_ytdlp_error(str(e), method != "none")}
    return {"ok": True, "sign_in": method, "title": info.get("title") or "", "duration": info.get("duration"),
            "uploader": info.get("uploader") or info.get("channel") or "", "age_limit": info.get("age_limit") or 0}


def _download_ytdlp(url: str, max_height: int, progress: ProgressFn) -> str:
    try:
        import yt_dlp  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("yt-dlp is not installed (pip install yt-dlp)") from e

    out_dir = downloads_dir()
    key = _cache_key(url)
    for f in out_dir.glob(f"yt_{key}.*"):
        if f.suffix.lower() in VIDEO_EXTS and f.stat().st_size > 0:
            progress(1.0, "Using cached download")
            return str(f)

    def hook(d):
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if total:
                progress(min(0.99, d.get("downloaded_bytes", 0) / total), f"Downloading {d.get('_percent_str', '').strip()}")
        elif d.get("status") == "finished":
            progress(0.99, "Merging streams")

    from ..ffmpeg_utils import find_binary

    opts = {
        "format": (f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
                   f"bestvideo[height<={max_height}]+bestaudio/best[height<={max_height}]/best"),
        "outtmpl": str(out_dir / f"yt_{key}.%(ext)s"),
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "progress_hooks": [hook],
        "retries": 5,
        "fragment_retries": 5,
        **cookie_opts(),
    }
    ff = find_binary("ffmpeg")
    if ff:
        opts["ffmpeg_location"] = os.path.dirname(ff)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            path = ydl.prepare_filename(info)
    except yt_dlp.utils.DownloadError as e:
        raise SourceUnavailable(explain_ytdlp_error(str(e), bool(cookie_opts()))) from None
    if not os.path.exists(path):
        stem = os.path.splitext(path)[0]
        for ext in (".mp4", ".mkv", ".webm"):
            if os.path.exists(stem + ext):
                path = stem + ext
                break
    if not os.path.exists(path):
        raise RuntimeError("yt-dlp finished but the output file was not found")
    title = (info or {}).get("title") or ""
    if title:
        (out_dir / f"yt_{key}.title.txt").write_text(title, encoding="utf-8")
    creator = (info or {}).get("uploader") or (info or {}).get("channel") or ""
    if creator:   # the creator's name makes the first discovery hashtag (#kaicenat)
        (out_dir / f"yt_{key}.creator.txt").write_text(creator, encoding="utf-8")
    return path


def fetch_source(source: str, max_height: int = 1080, progress: ProgressFn = _noop) -> str:
    """Return a local video path for a URL, file:// URL or local path."""
    local = resolve_local(source)
    if local:
        if os.path.isdir(local):
            vids = list_folder_videos(local)
            if not vids:
                raise RuntimeError(f"No video files in folder {local}")
            return vids[0]
        progress(1.0, "Local file")
        return local
    if not is_url(source):
        raise RuntimeError(f"Not a URL or existing file/folder: {source}")
    ext = Path(urlparse(source).path).suffix.lower()
    if ext in VIDEO_EXTS:
        try:
            return _download_direct(source, progress)
        except Exception:
            pass  # fall through to yt-dlp, which handles many direct links too
    return _download_ytdlp(source, max_height, progress)


def import_file(src_path: str, dest_dir: Path) -> str:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / Path(src_path).name
    if Path(src_path).resolve() != dest.resolve():
        shutil.copy2(src_path, dest)
    return str(dest)


def source_creator(path: str) -> str:
    p = Path(path)
    t = p.with_name(p.stem + ".creator.txt")
    return t.read_text(encoding="utf-8").strip() if t.exists() else ""


def source_title(path: str) -> str:
    p = Path(path)
    t = p.with_name(p.stem + ".title.txt")
    if t.exists():
        return t.read_text(encoding="utf-8").strip()
    return p.stem
