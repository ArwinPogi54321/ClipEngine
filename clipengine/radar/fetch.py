"""Resilient fetching: plain HTTP first, headless Chromium (Playwright) only
when a page is JS-rendered.

Policy: if a site answers with a bot wall (Cloudflare challenge, Vercel
security checkpoint, CAPTCHA, 401/403/429) we *do not* try to get past it with
a browser. The adapter reports `blocked`, the radar keeps running, and the
user can import campaigns manually (paste URL + brief) from the UI."""
from __future__ import annotations

import json
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

import requests

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0.0.0 Safari/537.36")
HEADERS = {"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9",
           "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8"}
BLOCK_MARKERS = ("just a moment", "cf-chl", "challenge-platform", "vercel security checkpoint",
                 "attention required", "captcha", "access denied", "ddos-guard", "are you a robot")
_BROWSER_LOCK = threading.Lock()


class Blocked(RuntimeError):
    """Site refused automated access (bot wall / auth)."""


def is_blocked(status: int, text: str) -> bool:
    if status in (401, 403, 429, 503):
        return True
    head = (text or "")[:6000].lower()
    return any(m in head for m in BLOCK_MARKERS) and len(text or "") < 60000


def http_get(url: str, timeout: float = 25, headers: Optional[Dict[str, str]] = None) -> Tuple[int, str]:
    r = requests.get(url, headers={**HEADERS, **(headers or {})}, timeout=timeout)
    return r.status_code, r.text


def http_page(url: str, timeout: float = 25) -> str:
    """GET a page; raise Blocked on a bot wall instead of returning it."""
    status, text = http_get(url, timeout=timeout)
    if is_blocked(status, text):
        kind = "Vercel security checkpoint" if "vercel" in text[:6000].lower() else \
            "Cloudflare challenge" if ("cf-chl" in text or "just a moment" in text[:6000].lower()) else f"HTTP {status}"
        raise Blocked(f"{kind} — automated access refused (HTTP {status})")
    return text


def http_json(url: str, method: str = "GET", body: Any = None, timeout: float = 25,
              headers: Optional[Dict[str, str]] = None) -> Any:
    h = {**HEADERS, "Accept": "application/json", **(headers or {})}
    if method == "POST":
        r = requests.post(url, json=body, headers=h, timeout=timeout)
    else:
        r = requests.get(url, headers=h, timeout=timeout)
    if is_blocked(r.status_code, r.text):
        raise Blocked(f"HTTP {r.status_code} from {url}")
    r.raise_for_status()
    return r.json()


def playwright_available() -> bool:
    try:
        import playwright.sync_api  # noqa: F401
        return True
    except ImportError:
        return False


def browser_get(url: str, wait_ms: int = 7000, timeout_ms: int = 45000, capture_json: bool = False,
                evaluate: Optional[str] = None) -> Dict[str, Any]:
    """Render a page in headless Chromium. Returns {status, html, text, url, json, eval}."""
    if not playwright_available():
        raise RuntimeError("Playwright not installed (pip install playwright && python -m playwright install chromium)")
    from playwright.sync_api import sync_playwright

    captured: List[Tuple[str, Any]] = []
    with _BROWSER_LOCK, sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            ctx = browser.new_context(user_agent=UA, viewport={"width": 1366, "height": 900}, locale="en-US")
            page = ctx.new_page()
            if capture_json:
                def on_resp(r):
                    if "json" in (r.headers.get("content-type") or ""):
                        try:
                            captured.append((r.url, r.json()))
                        except Exception:
                            pass
                page.on("response", on_resp)
            resp = page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            page.wait_for_timeout(wait_ms)
            try:
                page.mouse.wheel(0, 4000)
                page.wait_for_timeout(1200)
            except Exception:
                pass
            result = {
                "status": resp.status if resp else 0,
                "url": page.url,
                "html": page.content(),
                "text": page.inner_text("body"),
                "json": captured,
                "eval": page.evaluate(evaluate) if evaluate else None,
            }
        finally:
            browser.close()
    if is_blocked(result["status"], result["html"]):
        raise Blocked(f"bot wall at {url} (status {result['status']}) — not bypassing; use manual import")
    return result


# ------------------------------------------------------------- Next.js helpers
_FLIGHT_RE = re.compile(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)')


def next_flight(html: str) -> str:
    """Concatenate React Server Components flight chunks embedded in a Next.js page."""
    parts = []
    for raw in _FLIGHT_RE.findall(html or ""):
        try:
            parts.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return "".join(parts)


def objects_with_key(text: str, key: str, require: Tuple[str, ...] = (), levels_up: int = 0) -> List[Dict[str, Any]]:
    """Find JSON objects in `text` that contain `"key":` (optionally walk up N parents)."""
    dec = json.JSONDecoder()
    out: Dict[str, Dict[str, Any]] = {}
    for m in re.finditer(re.escape(f'"{key}"') + r"\s*:", text):
        j = m.start()
        for _ in range(levels_up + 1):
            depth = 0
            j -= 1
            while j >= 0:
                c = text[j]
                if c == "}":
                    depth += 1
                elif c == "{":
                    if depth == 0:
                        break
                    depth -= 1
                j -= 1
            if j < 0:
                break
        if j < 0:
            continue
        try:
            obj, _ = dec.raw_decode(text[j:])
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or any(r not in obj for r in require):
            continue
        oid = str(obj.get("id") or obj.get("_id") or obj.get("slug") or json.dumps(obj, sort_keys=True)[:200])
        out[oid] = obj
    return list(out.values())
