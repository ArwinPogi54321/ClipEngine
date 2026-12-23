"""Saved social accounts, each with its own browser window.

ClipEngine never sees, stores or types a password. Every account gets a private browser
folder under data/browser_profiles/. The person signs in there once, by hand, and the
browser itself keeps that account signed in for next time.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from . import db
from .paths import data_dir

# The only pages this module can ever open. Never build these from user input.
PLATFORM_URLS = {
    "tiktok": "https://www.tiktok.com/login",
    "youtube": "https://www.youtube.com/channel_switcher",
    "instagram": "https://www.instagram.com/",
}
BROWSER_LABELS = {"chrome": "Google Chrome", "edge": "Microsoft Edge", "brave": "Brave"}
_HANDLE = re.compile(r"[\w.\-·]{1,60}")
_ID = re.compile(r"[0-9a-f]{12}")
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


class AccountError(ValueError):
    """Something the person can fix; the message is shown to them."""


# ---------------------------------------------------------------- browsers
def _candidates() -> Dict[str, List[Path]]:
    if os.name == "nt":
        roots = [Path(os.environ[v]) for v in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA") if os.environ.get(v)]
        rel = {"chrome": "Google/Chrome/Application/chrome.exe", "edge": "Microsoft/Edge/Application/msedge.exe",
               "brave": "BraveSoftware/Brave-Browser/Application/brave.exe"}
        return {k: [r / p for r in roots] for k, p in rel.items()}
    if sys.platform == "darwin":
        apps = Path("/Applications")
        return {"chrome": [apps / "Google Chrome.app/Contents/MacOS/Google Chrome"],
                "edge": [apps / "Microsoft Edge.app/Contents/MacOS/Microsoft Edge"],
                "brave": [apps / "Brave Browser.app/Contents/MacOS/Brave Browser"]}
    names = {"chrome": ["google-chrome", "google-chrome-stable"], "edge": ["microsoft-edge"], "brave": ["brave-browser"]}
    return {k: [Path(p) for p in map(shutil.which, v) if p] for k, v in names.items()}


def installed_browsers() -> Dict[str, Path]:
    """Browsers found in their normal install folders, best first."""
    found = {k: next((p for p in paths if p.is_file()), None) for k, paths in _candidates().items()}
    return {k: p for k, p in found.items() if p}


# ---------------------------------------------------------------- accounts
def _clean(body: Dict[str, Any], platform: str) -> Dict[str, Any]:
    if platform not in PLATFORM_URLS:
        raise AccountError("Choose TikTok, YouTube or Instagram")
    handle = str(body.get("handle") or "").strip().lstrip("@").strip()
    if not _HANDLE.fullmatch(handle):
        raise AccountError("Enter the account's handle, like @myclips (letters, numbers, dots, dashes and underscores)")
    browser = str(body.get("browser") or "")
    if browser and browser not in BROWSER_LABELS:
        raise AccountError("Unknown browser")
    return {"platform": platform, "handle": handle, "name": str(body.get("name") or "").strip()[:80], "browser": browser}


def create(body: Dict[str, Any]) -> Dict[str, Any]:
    return _save(None, _clean(body, str(body.get("platform") or "")))


def update(aid: str, body: Dict[str, Any]) -> Dict[str, Any]:
    old = _get(aid)
    return _save(aid, _clean({**old, **body}, old["platform"]))


def _save(aid: Optional[str], fields: Dict[str, Any]) -> Dict[str, Any]:
    saved = db.save_account(aid, fields)
    if saved is None:
        raise AccountError(f"@{fields['handle']} is already saved for this platform")
    return saved


def _get(aid: str) -> Dict[str, Any]:
    a = db.get_account(aid)
    if not a:
        raise KeyError(aid)
    return a


def _profile_root(aid: str) -> Path:
    if not _ID.fullmatch(aid):
        raise KeyError(aid)
    return data_dir() / "browser_profiles" / aid


def delete(aid: str) -> None:
    """Forget the account and the sign-in its browser window kept."""
    _get(aid)
    root = _profile_root(aid)
    trash = root.with_name(f"{aid}.deleting")
    if root.exists():
        shutil.rmtree(trash, ignore_errors=True)
        try:
            root.rename(trash)  # all or nothing: Windows refuses while that browser window is open
        except OSError:
            raise AccountError("Close this account's browser window first, then remove it") from None
    db.delete_account(aid)
    shutil.rmtree(trash, ignore_errors=True)


# ---------------------------------------------------------------- launcher
def is_local_request(host: Optional[str], origin: Optional[str]) -> bool:
    """True when the request came from the app on this PC, not from some web page."""
    def loopback(url: str) -> bool:
        try:
            return urlsplit(url).hostname in _LOOPBACK
        except ValueError:
            return False
    return loopback(f"//{host or ''}") and (origin is None or loopback(origin))


def open_account(aid: str) -> Dict[str, Any]:
    a = _get(aid)
    found = installed_browsers()
    if not found:
        raise AccountError("Install Google Chrome, Microsoft Edge or Brave to open accounts")
    browser = a["browser"] or next(iter(found))
    if browser not in found:
        raise AccountError(f"{BROWSER_LABELS[browser]} isn't installed. Edit the account and pick another browser")
    # one folder per browser: Chrome and Edge can't share each other's data
    profile = _profile_root(aid) / browser
    profile.mkdir(parents=True, exist_ok=True)
    cmd = [str(found[browser]), f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check",
           PLATFORM_URLS[a["platform"]]]
    try:
        subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as e:
        raise AccountError(f"Could not start {BROWSER_LABELS[browser]}: {e.strerror or e}") from None
    if not a["browser"]:
        db.save_account(aid, {"browser": browser})  # keep using the browser that holds the sign-in
    db.touch_account(aid)
    return {"ok": True, "browser": BROWSER_LABELS[browser]}
