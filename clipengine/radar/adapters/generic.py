"""Generic watcher for any clipping site: JSON endpoint, RSS/Atom feed, or an
HTML page (links + text heuristics). Configured from the UI."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin

from ..fetch import Blocked, browser_get, http_page, next_flight
from ..models import Campaign, classify_type, extract_tags, norm_platforms, parse_cpm, parse_followers, parse_money
from .base import Adapter, AdapterResult

TITLE_KEYS = ("title", "name", "campaign_name", "campaignName", "headline")
URL_KEYS = ("url", "link", "href", "permalink", "slug")
ID_KEYS = ("id", "_id", "uuid", "slug", "campaign_id")
CPM_KEYS = ("cpm", "rate", "rate_per_one_thousand_views", "costPer1kViews", "payRate", "ratePer1k", "rpm", "payout_per_1k")
BUDGET_KEYS = ("budget", "totalBudget", "budget_total", "max_earnings", "budgetTotalRaw")
REMAIN_KEYS = ("remaining", "remainingBudget", "budget_remaining", "availableBudgetRaw", "available_budget")
DESC_KEYS = ("description", "summary", "brief", "details")
FOLLOW_KEYS = ("minimum_followers", "minFollowers", "min_followers", "followers_required")
APP_KEYS = ("requiresApplication", "is_application_only", "application_required", "requires_application")
PLAT_KEYS = ("platforms", "allowed_platforms", "acceptedPlatforms")


def _first(o: Dict[str, Any], keys) -> Any:
    for k in keys:
        if k in o and o[k] not in (None, ""):
            v = o[k]
            if isinstance(v, dict):
                v = v.get("value") or v.get("amount") or v.get("remaining")
            return v
    return None


def _looks_like_campaign_list(x: Any) -> bool:
    return isinstance(x, list) and len(x) > 0 and all(isinstance(i, dict) for i in x[:5]) and \
        sum(1 for i in x[:5] if _first(i, TITLE_KEYS)) >= min(2, len(x))


def find_lists(data: Any, depth: int = 0) -> List[List[Dict[str, Any]]]:
    if depth > 6:
        return []
    out = []
    if _looks_like_campaign_list(data):
        out.append(data)
    if isinstance(data, dict):
        for v in data.values():
            out += find_lists(v, depth + 1)
    elif isinstance(data, list):
        for v in data[:50]:
            if isinstance(v, (dict, list)):
                out += find_lists(v, depth + 1)
    return out


def from_json(source: str, data: Any, base_url: str) -> List[Campaign]:
    lists = find_lists(data)
    if not lists:
        return []
    items = max(lists, key=len)
    out = []
    for o in items:
        title = str(_first(o, TITLE_KEYS) or "").strip()
        if not title:
            continue
        ext = str(_first(o, ID_KEYS) or hashlib.sha1(title.encode()).hexdigest()[:12])
        url = _first(o, URL_KEYS) or ""
        url = urljoin(base_url, str(url)) if url else base_url
        desc = str(_first(o, DESC_KEYS) or "")
        tags, ments = extract_tags(desc)
        fol = _first(o, FOLLOW_KEYS)
        app = _first(o, APP_KEYS)
        out.append(Campaign(
            source=source, external_id=ext, title=title, url=url, description=desc,
            campaign_type=classify_type(title, desc, str(o.get("type") or "")),
            cpm=parse_money(_first(o, CPM_KEYS)) or parse_cpm(desc),
            budget_total=parse_money(_first(o, BUDGET_KEYS)), budget_remaining=parse_money(_first(o, REMAIN_KEYS)),
            min_followers=int(fol) if isinstance(fol, (int, float)) else parse_followers(desc),
            application_required=bool(app) if app is not None else None,
            status=str(o.get("status") or "unknown").lower().replace("campaign_status_", ""),
            platforms=norm_platforms(_first(o, PLAT_KEYS) or []), hashtags=tags, required_mentions=ments,
        ))
    return out


def from_rss(source: str, text: str) -> List[Campaign]:
    import feedparser  # type: ignore
    feed = feedparser.parse(text)
    out = []
    for e in feed.entries[:200]:
        title = e.get("title") or ""
        desc = re.sub(r"<[^>]+>", " ", e.get("summary") or "")
        tags, ments = extract_tags(desc)
        out.append(Campaign(source=source, external_id=str(e.get("id") or e.get("link") or title)[:200], title=title,
                            url=e.get("link") or "", description=desc[:2000], campaign_type=classify_type(title, desc),
                            cpm=parse_cpm(title + " " + desc), min_followers=parse_followers(desc), hashtags=tags,
                            required_mentions=ments))
    return out


def from_html(source: str, html: str, base_url: str, link_pattern: str = "") -> List[Campaign]:
    flight = next_flight(html)
    if flight:
        try:
            # try JSON lists embedded in the Next.js payload
            for m in re.finditer(r"\[\{\"", flight):
                try:
                    arr, _ = json.JSONDecoder().raw_decode(flight[m.start():])
                except json.JSONDecodeError:
                    continue
                cs = from_json(source, arr, base_url)
                if len(cs) >= 2:
                    return cs
        except Exception:
            pass
    pat = re.compile(link_pattern or r"campaign|bount|/c/|/gig|/job", re.I)
    out: Dict[str, Campaign] = {}
    for m in re.finditer(r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', html, re.S | re.I):
        href, inner = m.group(1), m.group(2)
        if not pat.search(href):
            continue
        text = re.sub(r"<[^>]+>", " ", inner)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) < 4:
            continue
        url = urljoin(base_url, href)
        out[url] = Campaign(source=source, external_id=hashlib.sha1(url.encode()).hexdigest()[:16], title=text[:140], url=url,
                            description=text, campaign_type=classify_type(text), cpm=parse_cpm(text),
                            min_followers=parse_followers(text))
    return list(out.values())


class GenericAdapter(Adapter):
    label = "Custom source"

    def __init__(self, cfg: Dict[str, Any], use_browser: bool = True, enrich: bool = False) -> None:
        super().__init__(use_browser, enrich)
        self.cfg = cfg
        self.name = self.source_name(cfg)
        self.label = cfg.get("label") or cfg.get("url")
        self.homepage = cfg.get("url", "")

    @staticmethod
    def source_name(cfg: Dict[str, Any]) -> str:
        return "custom_" + (cfg.get("id") or hashlib.sha1(cfg.get("url", "").encode()).hexdigest()[:8])

    def fetch(self) -> AdapterResult:
        url = self.cfg["url"]
        kind = (self.cfg.get("kind") or "auto").lower()
        try:
            text = http_page(url)  # bot wall -> Blocked (reported, never bypassed)
            method = "http"
            stripped = text.lstrip()
            if kind == "json" or (kind == "auto" and stripped[:1] in "[{"):
                cs = from_json(self.name, json.loads(text), url)
            elif kind == "rss" or (kind == "auto" and ("<rss" in stripped[:500] or "<feed" in stripped[:500])):
                cs = from_rss(self.name, text)
            else:
                cs = from_html(self.name, text, url, self.cfg.get("link_pattern") or "")
                if not cs and self.use_browser and method == "http":
                    cs = from_html(self.name, browser_get(url)["html"], url, self.cfg.get("link_pattern") or "")
                    method = "browser"
            if not cs:
                return AdapterResult(self.name, state="degraded", method=method, message="Fetched but found no campaign-like items")
            return AdapterResult(self.name, campaigns=cs, method=method, message=f"{len(cs)} items")
        except Blocked as e:
            return AdapterResult(self.name, state="blocked", method="none", message=str(e))
        except Exception as e:  # noqa: BLE001
            return AdapterResult(self.name, state="error", method="none", message=str(e)[:300])

    def fetch_single(self, url: str) -> Optional[Campaign]:
        return None
