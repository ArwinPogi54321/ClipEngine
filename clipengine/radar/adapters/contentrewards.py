"""Content Rewards (contentrewards.com/c/discover).

The discover page is a Next.js app that server-renders every listed campaign
into the RSC flight payload, so plain HTTP is enough. Each new campaign is
then enriched from its detail page (contentTypes, status, pre-approval,
creator requirements)."""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from ... import db
from ..fetch import Blocked, browser_get, http_get, http_page, next_flight, objects_with_key
from ..models import Campaign, classify_type, extract_tags, norm_platforms, parse_followers, parse_money
from .base import Adapter, AdapterResult

BASE = "https://contentrewards.com"
DISCOVER = f"{BASE}/c/discover"


def campaign_url(cid: str) -> str:
    return f"{BASE}/c/campaigns/{cid}"


def parse_discover(html: str) -> List[Campaign]:
    flight = next_flight(html)
    objs = objects_with_key(flight, "requiresApplication", require=("id", "title"))
    out: List[Campaign] = []
    now_ms = time.time() * 1000
    for o in objs:
        if "availableBudgetRaw" not in o and "budgetTotalRaw" not in o:
            continue
        ptype = (o.get("type") or "cpm").lower()
        cpm = None
        if ptype == "cpm":
            cpm = o.get("payoutSortRaw")
            if cpm is None:
                cpm = parse_money(str(o.get("ratePer1kLabel") or "").replace("$$", "$"))
        status = "active"
        opens = o.get("opensAt")
        closes = o.get("closesAt")
        if isinstance(opens, (int, float)) and opens > now_ms:
            status = "upcoming"
        if isinstance(closes, (int, float)) and closes < now_ms:
            status = "ended"
        desc = o.get("description") or ""
        tags, mentions = extract_tags(desc)
        out.append(Campaign(
            source="contentrewards",
            external_id=str(o["id"]),
            title=(o.get("title") or "").replace("$$", "$").strip(),
            url=campaign_url(o["id"]),
            brand=o.get("brand") or "",
            description=desc,
            campaign_type=classify_type(o.get("title") or "", desc),
            payout_type=ptype if ptype in ("cpm", "pool") else "unknown",
            cpm=float(cpm) if cpm is not None else None,
            budget_total=_f(o.get("budgetTotalRaw")),
            budget_remaining=_f(o.get("availableBudgetRaw")),
            min_followers=None,
            application_required=bool(o.get("requiresApplication")),
            status=status,
            platforms=norm_platforms(o.get("platforms")),
            hashtags=tags,
            required_mentions=mentions,
            thumbnail=o.get("thumbnail") or "",
            category=o.get("category") or "",
            max_payout=(o.get("maxPayoutCents") or 0) / 100 or None,
            extra={"creators": o.get("creatorCountRaw"), "submissions": o.get("submissionCountRaw"),
                   "verified": o.get("isVerified"), "pool": o.get("poolLabel"), "group": (o.get("group") or {}).get("name")},
        ))
    return out


def parse_detail(html: str) -> Dict[str, Any]:
    """Extract authoritative fields from a campaign detail page."""
    flight = next_flight(html)
    info: Dict[str, Any] = {}
    objs = objects_with_key(flight, "contentTypes")
    if objs:
        types: List[str] = []
        for o in objs:
            ct = o.get("contentTypes")
            if isinstance(ct, list):
                for t in ct:
                    v = t.get("id") if isinstance(t, dict) else t
                    if isinstance(v, str) and v not in types:
                        types.append(v)
            if o.get("id") and isinstance(o.get("status"), str):
                info["status"] = o["status"]
        info["content_types"] = types
        bc = next((x.get("briefCounts") for x in objs if isinstance(x.get("briefCounts"), dict)), None)
        if bc is None:
            m = re.search(r'"briefCounts":\s*\{\s*"contentRules":\s*\d+,\s*"creatorRequirements":\s*(\d+)', flight)
            bc = {"creatorRequirements": int(m.group(1))} if m else {}
        info["creator_requirements"] = bc.get("creatorRequirements")
    pre = re.search(r'"requirement":\s*\{\s*"preApproval":\s*(true|false)', flight)
    if pre:
        info["pre_approval"] = pre.group(1) == "true"
    # Creator requirement text, if rendered, may state a follower minimum.
    m = re.search(r'"creatorRequirements":\s*\[(.{0,3000}?)\]', flight)
    req_text = m.group(1) if m else ""
    info["min_followers"] = parse_followers(req_text)
    rules = re.findall(r'"(?:content|text|body)":\s*"([^"]{10,400})"', m.group(1)) if m else []
    info["requirements_text"] = rules[:10]
    return info


def apply_detail(c: Campaign, info: Dict[str, Any]) -> Campaign:
    ctypes = [str(t).lower() for t in info.get("content_types") or []]
    if ctypes:
        if "clipping" in ctypes:
            c.campaign_type = "clipping"
        elif any("ugc" in t or "original" in t or "faceless" in t for t in ctypes):
            c.campaign_type = "ugc"
        elif any("music" in t or "sound" in t for t in ctypes):
            c.campaign_type = "music"
        else:
            c.campaign_type = classify_type(c.title, c.description, ctypes[0])
    st = (info.get("status") or "").lower()
    if st in ("active", "paused", "ended", "completed", "draft"):
        c.status = "ended" if st == "completed" else ("paused" if st == "draft" else st)
    if info.get("pre_approval") is True:
        c.application_required = True
    if info.get("min_followers") is not None:
        c.min_followers = int(info["min_followers"])
    elif info.get("creator_requirements") == 0:
        c.min_followers = 0
    c.extra = {**c.extra, "content_types": ctypes, "creator_requirements": info.get("creator_requirements"),
               "requirements_text": info.get("requirements_text")}
    return c


def _f(v) -> Optional[float]:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


class ContentRewardsAdapter(Adapter):
    name = "contentrewards"
    label = "Content Rewards"
    homepage = DISCOVER
    max_enrich_per_poll = 120

    def _get(self, url: str) -> tuple[str, str]:
        html = http_page(url)  # raises Blocked on a bot wall (never bypassed)
        if "__next_f" in html or not self.use_browser:
            return html, "http"
        # server HTML had no data: page is client-rendered -> render it
        return browser_get(url, wait_ms=5000)["html"], "browser"

    def fetch(self) -> AdapterResult:
        res = AdapterResult(self.name)
        try:
            html, res.method = self._get(DISCOVER)
        except Blocked as e:
            return AdapterResult(self.name, state="blocked", method="none", message=str(e))
        campaigns = parse_discover(html)
        if not campaigns:
            return AdapterResult(self.name, state="degraded", method=res.method,
                                 message="Page loaded but no campaigns parsed (layout may have changed)")
        if self.enrich:
            self._enrich(campaigns)
        res.campaigns = campaigns
        res.message = f"{len(campaigns)} campaigns"
        return res

    def _enrich(self, campaigns: List[Campaign]) -> None:
        cached = db.enriched_keys(self.name)
        todo = []
        for c in campaigns:
            prev = cached.get(c.key)
            if prev:
                for k in ("campaign_type", "min_followers", "status"):
                    if prev.get(k) is not None:
                        setattr(c, k, prev[k])
                if prev.get("application_required"):
                    c.application_required = True
                c.extra = {**c.extra, **{k: v for k, v in (prev.get("extra") or {}).items() if k in ("content_types", "creator_requirements", "requirements_text")}}
            else:
                todo.append(c)
        todo = todo[: self.max_enrich_per_poll]

        def work(c: Campaign):
            try:
                status, html = http_get(c.url, timeout=20)
                if status == 200:
                    apply_detail(c, parse_detail(html))
                    return c.key
            except Exception:
                return None
            return None

        with ThreadPoolExecutor(max_workers=4) as ex:
            done = [k for k in ex.map(work, todo) if k]
        self._enriched_now = set(done)

    def enriched_now(self) -> set:
        return getattr(self, "_enriched_now", set())

    def fetch_single(self, url: str) -> Optional[Campaign]:
        m = re.search(r"/campaigns/([0-9a-f-]{36})", url)
        if not m:
            return None
        html, _ = self._get(url)
        flight = next_flight(html)
        objs = objects_with_key(flight, "contentTypes", require=("id", "name"))
        if not objs:
            return None
        o = max(objs, key=lambda x: len(x))
        c = Campaign(
            source=self.name, external_id=m.group(1), title=o.get("name") or "", url=campaign_url(m.group(1)),
            brand=o.get("organizationName") or "", description=o.get("description") or "",
            cpm=(o.get("cpmMaxRateCents") or 0) / 100 or None,
            budget_total=(o.get("budgetCents") or 0) / 100 or None,
            budget_remaining=((o.get("budgetCents") or 0) - ((o.get("metrics") or {}).get("budgetSpentCents") or 0)) / 100 or None,
            platforms=norm_platforms(o.get("platforms")), thumbnail="", status="active",
            application_required=False,
        )
        c.hashtags, c.required_mentions = extract_tags(c.description)
        return apply_detail(c, parse_detail(html))
