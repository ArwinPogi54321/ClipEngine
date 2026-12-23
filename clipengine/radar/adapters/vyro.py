"""Vyro (vyro.com/campaigns): Next.js page with campaign objects in the RSC
payload, including budget, CPM, requirements and FTC disclosure rules."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..fetch import Blocked, browser_get, http_page, next_flight, objects_with_key
from ..models import Campaign, classify_type, norm_platforms, parse_followers
from .base import Adapter, AdapterResult

BASE = "https://vyro.com"
LIST = f"{BASE}/campaigns"


def _num(v) -> Optional[float]:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _find_followers(req: Dict[str, Any]) -> Optional[int]:
    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if "follower" in k.lower() and isinstance(v, (int, float)):
                    return int(v)
                r = walk(v)
                if r is not None:
                    return r
        elif isinstance(x, list):
            for v in x:
                r = walk(v)
                if r is not None:
                    return r
        return None
    return walk(req)


def parse_campaigns(html: str) -> List[Campaign]:
    flight = next_flight(html)
    objs = objects_with_key(flight, "payoutModel", require=("id", "name", "budget"))
    out: List[Campaign] = []
    for o in objs:
        req = o.get("requirements") or {}
        text = req.get("text") or {}
        rules = req.get("platformRules") or {}
        mentions = []
        for accts in (rules.get("requiredTaggedAccounts") or {}).values():
            for a in accts or []:
                a = "@" + str(a).lstrip("@")
                if a not in mentions:
                    mentions.append(a)
        ftc = text.get("ftcDisclosureHashtags") or []
        hashtags = ["#" + str(h).lstrip("#") for h in (text.get("hashtags") or []) + ftc]
        budget = o.get("budget") or {}
        payout = o.get("payoutModel") or {}
        status = ((o.get("status") or {}).get("id") or "unknown").lower()
        followers = _find_followers(req)
        if followers is None:
            followers = parse_followers(str(req))
        out.append(Campaign(
            source="vyro",
            external_id=str(o["id"]),
            title=o.get("name") or "",
            url=f"{BASE}/campaigns/{o.get('slug') or o['id']}",
            brand=(o.get("workspace") or {}).get("name") or "",
            description="",
            campaign_type=classify_type(o.get("name") or "", "", o.get("type") or ""),
            payout_type="cpm" if str(payout.get("model", "")).upper() == "CPM" else str(payout.get("model") or "unknown").lower(),
            cpm=_num(payout.get("payRate") or o.get("headlineRate")),
            budget_total=_num(budget.get("value")),
            budget_remaining=_num(budget.get("remaining")),
            min_followers=followers if followers is not None else 0,
            application_required=bool(o.get("isLocked")),
            status="active" if status == "active" else status,
            platforms=norm_platforms((o.get("targeting") or {}).get("platforms")),
            hashtags=hashtags,
            required_mentions=mentions,
            disclosure_required=bool(ftc) or bool(rules.get("ftcDisclosure")),
            thumbnail=(o.get("workspace") or {}).get("image") or "",
            extra={"goal": o.get("goal"), "service_model": o.get("serviceModel"), "locked": o.get("isLocked"),
                   "min_views_per_clip": req.get("minViewsPerClip"), "subtitles_required": (req.get("subtitles") or {}).get("required"),
                   "media_links": [m.get("url") for m in (o.get("media") or {}).get("links", []) if m.get("url")],
                   "end_date": o.get("endDate"), "languages": (o.get("targeting") or {}).get("languages")},
        ))
    return out


class VyroAdapter(Adapter):
    name = "vyro"
    label = "Vyro"
    homepage = LIST

    def fetch(self) -> AdapterResult:
        method = "http"
        try:
            html = http_page(LIST)
            if "__next_f" not in html and self.use_browser:
                html = browser_get(LIST)["html"]  # client-rendered page, not a bot wall
                method = "browser"
        except Blocked as e:
            return AdapterResult(self.name, state="blocked", method=method,
                                 message=f"{e}. Import campaigns manually from the Radar page.")
        cs = parse_campaigns(html)
        if not cs:
            return AdapterResult(self.name, state="degraded", method=method, message="No campaigns parsed")
        return AdapterResult(self.name, campaigns=cs, method=method, message=f"{len(cs)} public campaigns")
