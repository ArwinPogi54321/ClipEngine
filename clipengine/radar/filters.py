"""Eligibility filter engine.

Defaults (editable in the UI):
  min_followers == 0, application_required == false, campaign_type == clipping,
  remaining_budget > 0, status active. Optional: min CPM, platforms, keywords.

`evaluate()` returns (eligible, reasons[]) so the UI can show *why* a campaign
was excluded.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from .models import Campaign

DEFAULT_FILTERS: Dict = {
    "max_min_followers": 0,
    "require_no_application": True,
    "campaign_types": ["clipping"],
    "require_budget": True,
    "require_active": True,
    "min_cpm": 0.0,
    "platforms": [],
    "keywords": [],
    "exclude_keywords": [],
    "treat_unknown_as_pass": True,
}


def evaluate(c: Campaign, filters: Dict | None = None) -> Tuple[bool, List[str]]:
    f = {**DEFAULT_FILTERS, **(filters or {})}
    lenient = bool(f.get("treat_unknown_as_pass", True))
    reasons: List[str] = []

    maxf = f.get("max_min_followers")
    if maxf is not None and maxf != "":
        if c.min_followers is None:
            if not lenient:
                reasons.append("follower requirement unknown")
        elif c.min_followers > int(maxf):
            reasons.append(f"requires {c.min_followers:,} followers")

    if f.get("require_no_application"):
        if c.application_required is None:
            if not lenient:
                reasons.append("application requirement unknown")
        elif c.application_required:
            reasons.append("application / approval required")

    types = [t.lower() for t in (f.get("campaign_types") or [])]
    if types:
        if c.campaign_type == "unknown":
            if not lenient:
                reasons.append("campaign type unknown")
        elif c.campaign_type not in types:
            reasons.append(f"type is {c.campaign_type}, not {'/'.join(types)}")

    if f.get("require_budget"):
        remaining = c.budget_remaining
        if remaining is None and c.budget_total is not None:
            remaining = c.budget_total
        if remaining is None:
            if not lenient:
                reasons.append("budget unknown")
        elif remaining <= 0:
            reasons.append("no budget remaining")

    if f.get("require_active"):
        if c.status in ("ended", "paused", "completed", "upcoming"):
            reasons.append(f"status is {c.status}")
        elif c.status == "unknown" and not lenient:
            reasons.append("status unknown")

    min_cpm = float(f.get("min_cpm") or 0)
    if min_cpm > 0:
        if c.cpm is None:
            if not lenient:
                reasons.append("CPM unknown")
        elif c.cpm < min_cpm:
            reasons.append(f"CPM ${c.cpm:g} < ${min_cpm:g}")

    plats = [p.lower() for p in (f.get("platforms") or [])]
    if plats and c.platforms and not set(plats) & set(p.lower() for p in c.platforms):
        reasons.append(f"platforms {','.join(c.platforms)} don't include {','.join(plats)}")

    hay = f"{c.title} {c.brand} {c.description} {c.category}".lower()
    kws = [k.lower().strip() for k in (f.get("keywords") or []) if k.strip()]
    if kws and not any(k in hay for k in kws):
        reasons.append("no keyword match")
    ex = [k.lower().strip() for k in (f.get("exclude_keywords") or []) if k.strip()]
    hit = [k for k in ex if k in hay]
    if hit:
        reasons.append(f"excluded keyword: {hit[0]}")

    return (not reasons), reasons
