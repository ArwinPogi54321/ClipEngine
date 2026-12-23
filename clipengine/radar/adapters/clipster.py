"""Clipster (clipster.com/discover): the SPA reads a public JSON API at
api.clipster.com/campaigns/public, which exposes type, follower minimum,
application flag, CPM and budget directly."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..fetch import Blocked, browser_get, http_json
from ..models import Campaign, classify_type, norm_platforms
from .base import Adapter, AdapterResult

API = "https://api.clipster.com/campaigns/public"
SITE = "https://www.clipster.com"


def _f(v) -> Optional[float]:
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def parse_item(o: Dict[str, Any]) -> Campaign:
    ctype = str(o.get("type") or "").replace("CAMPAIGN_TYPE_", "").lower()
    status = str(o.get("status") or "").replace("CAMPAIGN_STATUS_", "").lower() or "unknown"
    max_earn = _f(o.get("max_earnings"))
    spent = _f((o.get("statistics") or {}).get("potential_earnings"))
    remaining = (max_earn - spent) if (max_earn is not None and spent is not None) else max_earn
    tags = (o.get("caption_requirements") or {}).get("required_tags") or []
    guidelines = " ".join(g.get("content", "") for g in (o.get("guidelines") or []) if isinstance(g, dict))
    disclosure = "#ad" in guidelines.lower() or "#sponsored" in guidelines.lower()
    name = o.get("name") or ""
    return Campaign(
        source="clipster",
        external_id=str(o.get("id")),
        title=name,
        url=f"{SITE}/campaigns/{o.get('id')}",
        brand="",
        description=(o.get("description") or "") + ("\n" + guidelines if guidelines else ""),
        campaign_type=classify_type(name, o.get("description") or "", ctype) if ctype else classify_type(name, guidelines),
        payout_type="cpm" if (o.get("pay_summary") or {}).get("mode", "CPM_ONLY").startswith("CPM") else "flat",
        cpm=_f(o.get("rate_per_one_thousand_views") or (o.get("pay_summary") or {}).get("max_rate_per_one_thousand_views")),
        budget_total=max_earn,
        budget_remaining=round(remaining, 2) if remaining is not None else None,
        min_followers=int(o["minimum_followers"]) if o.get("minimum_followers") is not None else 0,
        application_required=bool(o.get("is_application_only")) or bool(o.get("is_discord_exclusive")),
        status=status,
        platforms=norm_platforms(o.get("allowed_platforms")),
        hashtags=["#" + str(t).lstrip("#") for t in tags],
        disclosure_required=disclosure or None,
        thumbnail=o.get("thumbnail_url") or "",
        category=str(o.get("category") or "").replace("CAMPAIGN_CATEGORY_", "").title(),
        max_payout=_f(o.get("max_earnings_per_submission")),
        extra={"min_views": o.get("minimum_views_for_earnings"), "require_sound": o.get("require_sound_usage"),
               "min_duration_s": o.get("minimum_submission_duration_seconds"), "discord": o.get("discord_invite_url"),
               "guidelines": [g.get("content") for g in (o.get("guidelines") or []) if isinstance(g, dict)][:12],
               "asset_links": o.get("asset_links")},
    )


def parse_page(data: Dict[str, Any]) -> List[Campaign]:
    items = ((data or {}).get("data") or {}).get("campaigns") or []
    return [parse_item(o) for o in items if isinstance(o, dict) and o.get("id")]


class ClipsterAdapter(Adapter):
    name = "clipster"
    label = "Clipster"
    homepage = f"{SITE}/discover"
    max_pages = 10

    def fetch(self) -> AdapterResult:
        cs: List[Campaign] = []
        try:
            page = 1
            while page <= self.max_pages:
                data = http_json(f"{API}?limit=50&include_discord_exclusive=false&status=CAMPAIGN_STATUS_ACTIVE&page={page}&sort=-launched_at",
                                 headers={"Origin": SITE, "Referer": SITE + "/"})
                batch = parse_page(data)
                cs += batch
                pag = ((data or {}).get("metadata") or {}).get("pagination") or {}
                if not batch or page >= int(pag.get("total_pages") or 1):
                    break
                page += 1
            return AdapterResult(self.name, campaigns=cs, method="json-api", message=f"{len(cs)} active campaigns")
        except Blocked as e:
            return AdapterResult(self.name, state="blocked", method="json-api",
                                 message=f"{e}. Import campaigns manually from the Radar page.")
        except Exception as e:  # noqa: BLE001 - API shape changed / network: try rendering the SPA
            if not self.use_browser:
                return AdapterResult(self.name, state="blocked", method="none", message=str(e)[:300])
            try:
                r = browser_get(self.homepage, capture_json=True)
                for url, body in r["json"]:
                    if "campaigns/public" in url:
                        cs += parse_page(body)
                uniq = {c.key: c for c in cs}
                if uniq:
                    return AdapterResult(self.name, campaigns=list(uniq.values()), method="browser",
                                         message=f"{len(uniq)} campaigns (API blocked, used browser)")
                return AdapterResult(self.name, state="degraded", method="browser", message="Browser loaded, no campaign API seen")
            except Exception as e2:  # noqa: BLE001
                return AdapterResult(self.name, state="blocked", method="browser", message=str(e2)[:300])
