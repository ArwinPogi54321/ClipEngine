"""Clipping.net (clipping.net/c/discover).

The discover page is server-rendered, but the site fronts automated clients
with a Vercel security checkpoint (HTTP 429). When that happens the adapter
reports `blocked` (it does not try to get past the checkpoint) and the UI
offers manual import: paste a campaign URL and its brief. When the page is
reachable, campaign cards are parsed straight from the HTML."""
from __future__ import annotations

import html as htmllib
import re
from typing import Dict, List, Optional

from ..fetch import Blocked, http_page
from ..models import Campaign, classify_type, parse_money
from .base import Adapter, AdapterResult

SITE = "https://clipping.net"
DISCOVER = f"{SITE}/c/discover"
BLOCK_HELP = ("Clipping.net is behind a Vercel security checkpoint for automated clients. "
              "Open clipping.net/c/discover in your browser and use 'Import campaign' to paste a campaign URL + brief.")


def _text(fragment: str) -> str:
    t = re.sub(r"<(br|/p|/div|/li|/h\d|/span)[^>]*>", "\n", fragment, flags=re.I)
    t = re.sub(r"<[^>]+>", "", t)
    t = htmllib.unescape(t)
    return "\n".join(ln.strip() for ln in t.splitlines() if ln.strip())


def parse_card(href: str, text: str, img: str = "") -> Optional[Campaign]:
    slug = href.rstrip("/").split("/c/")[-1].split("?")[0]
    if not slug or slug == "discover":
        return None
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return None
    title = lines[0]
    low = text.lower()
    cpm = None
    m = re.search(r"\$\s*([\d,.]+\s*[kKmM]?)\s*(?:to\s*\$\s*([\d,.]+\s*[kKmM]?))?\s*\n?\s*/\s*100\s*k", text, re.I)
    if m and parse_money(m.group(1)) is not None:
        cpm = parse_money(m.group(1)) / 100.0  # $ per 100K views -> $ per 1K
    else:
        m = re.search(r"\$\s*([\d,.]+\s*[kKmM]?)\s*per\s*1\s*m", text, re.I)
        if m and parse_money(m.group(1)) is not None:
            cpm = parse_money(m.group(1)) / 1000.0
    private = "private campaign" in low
    status = "active" if re.search(r"\blive\b|taking clips", low) else "unknown"
    if re.search(r"\bended\b|\bclosed\b|\bpaused\b", low):
        status = "ended"
    pools = re.search(r"\+\s*\$\s*([\d,.]+\s*[kKmM]?)\s*in pools", text, re.I)
    ctype_line = next((ln for ln in lines[:5] if re.search(r"\b(clipping|ugc|music|sound)\b.*campaign", ln, re.I)), "")
    return Campaign(
        source="clippingnet", external_id=slug, title=title, url=f"{SITE}/c/{slug}",
        description=" | ".join(lines[1:12]),
        campaign_type=classify_type(title, ctype_line, ctype_line) if ctype_line else classify_type(title, text),
        payout_type="cpm", cpm=round(cpm, 4) if cpm is not None else None,
        budget_total=parse_money(pools.group(1)) if pools else None, budget_remaining=None,
        min_followers=0, application_required=private, status=status, platforms=[], thumbnail=img,
        extra={"private": private},
    )


def parse_html(html: str) -> List[Campaign]:
    out: Dict[str, Campaign] = {}
    for m in re.finditer(r'<a[^>]+href="((?:https://clipping\.net)?/c/[^"#?]+)"[^>]*>(.*?)</a>', html or "", re.S | re.I):
        c = parse_card(m.group(1), _text(m.group(2)))
        if c and (c.key not in out or len(c.description) > len(out[c.key].description)):
            out[c.key] = c
    return list(out.values())


class ClippingNetAdapter(Adapter):
    name = "clippingnet"
    label = "Clipping.net"
    homepage = DISCOVER

    def fetch(self) -> AdapterResult:
        try:
            html = http_page(DISCOVER)
        except Blocked as e:
            return AdapterResult(self.name, state="blocked", method="http", message=f"{e}. {BLOCK_HELP}")
        except Exception as e:  # noqa: BLE001
            return AdapterResult(self.name, state="error", method="http", message=str(e)[:300])
        cs = parse_html(html)
        if not cs:
            return AdapterResult(self.name, state="degraded", method="http",
                                 message="Page reachable but no campaign cards parsed. " + BLOCK_HELP)
        return AdapterResult(self.name, campaigns=cs, method="http", message=f"{len(cs)} campaigns")
