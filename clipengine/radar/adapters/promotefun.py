"""Promote.fun: a Vite SPA backed by Convex. We call the same public Convex
query the site uses (campaigns:listCampaigns) over HTTP."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..fetch import Blocked, browser_get, http_json
from ..models import Campaign, classify_type, norm_platforms
from .base import Adapter, AdapterResult

CONVEX = "https://dapper-duck-781.convex.cloud/api/query"
SITE = "https://www.promote.fun"


def parse_items(items: List[Dict[str, Any]]) -> List[Campaign]:
    out = []
    for o in items:
        if not isinstance(o, dict) or not o.get("_id"):
            continue
        title = (o.get("title") or "").strip()
        out.append(Campaign(
            source="promotefun",
            external_id=str(o["_id"]),
            title=title,
            url=f"{SITE}/campaigns/{o['_id']}",
            description=o.get("description") or "",
            # Promote.fun campaigns are "post this brand content" clip/repost briefs.
            campaign_type=classify_type(title, o.get("description") or "") if classify_type(title, o.get("description") or "") != "unknown" else "clipping",
            payout_type="cpm",
            cpm=_f(o.get("costPer1kViews")),
            budget_total=_f(o.get("totalBudget")),
            budget_remaining=_f(o.get("remainingBudget")),
            min_followers=None,
            application_required=None,
            status="active",
            platforms=norm_platforms(o.get("acceptedPlatforms")),
            thumbnail="",
            extra={"labels": o.get("labels"), "created": o.get("_creationTime")},
        ))
    return out


def _f(v) -> Optional[float]:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


class PromoteFunAdapter(Adapter):
    name = "promotefun"
    label = "Promote.fun"
    homepage = f"{SITE}/campaigns"
    max_pages = 8

    def fetch(self) -> AdapterResult:
        items: List[Dict[str, Any]] = []
        cursor = None
        try:
            for _ in range(self.max_pages):
                data = http_json(CONVEX, method="POST", body={
                    "path": "campaigns:listCampaigns",
                    "args": {"status": "active", "sort": "newest", "labelIds": [],
                             "paginationOpts": {"numItems": 50, "cursor": cursor}},
                    "format": "json"})
                if data.get("status") != "success":
                    raise RuntimeError(data.get("errorMessage") or "convex query failed")
                val = data.get("value") or {}
                items += val.get("page") or []
                if val.get("isDone") or not val.get("continueCursor"):
                    break
                cursor = val["continueCursor"]
            cs = parse_items(items)
            return AdapterResult(self.name, campaigns=cs, method="json-api",
                                 message=f"{len(cs)} active campaigns (remaining budget not public; total shown)")
        except Blocked as e:
            return AdapterResult(self.name, state="blocked", method="json-api",
                                 message=f"{e}. Import campaigns manually from the Radar page.")
        except Exception as e:  # noqa: BLE001 - query shape changed: try rendering the SPA
            if self.use_browser:
                try:
                    r = browser_get(self.homepage, capture_json=True)
                    for _url, body in r["json"]:
                        if isinstance(body, dict) and isinstance((body.get("value") or {}), dict):
                            items += (body.get("value") or {}).get("page") or []
                    cs = parse_items(items)
                    if cs:
                        return AdapterResult(self.name, campaigns=cs, method="browser", message=f"{len(cs)} campaigns via browser")
                except Exception:
                    pass
            return AdapterResult(self.name, state="error", method="json-api", message=str(e)[:300])
