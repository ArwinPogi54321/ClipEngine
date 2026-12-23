"""Adapter parsing against fixtures shaped like each site's real payload
(structure captured from the live sites; values are synthetic)."""
import json

import pytest

from clipengine.radar import fetch
from clipengine.radar.adapters import BUILTIN, build_adapters
from clipengine.radar.adapters import clippingnet, clipster, contentrewards, generic, promotefun, vyro
from clipengine.radar.filters import evaluate
from clipengine.radar.monitor import run_adapter

CR_ITEM = {
    "availableBudgetRaw": 119497.96, "brand": "Clip Farm", "budgetTotalRaw": 120000, "budgetSpentRaw": 502.04,
    "category": "Entertainment", "creatorCountRaw": 29, "description": "Clip the best pulls and the big hype. #modorips",
    "id": "20d56579-a0c2-46dd-96d3-3f68df810602", "isVerified": True, "opensAt": None, "platforms": ["instagram", "tiktok", "youtube"],
    "requiresApplication": False, "title": "Modo Rips Clipping", "maxPayoutCents": 35000, "payoutSortRaw": 1.5,
    "ratePer1kLabel": "$$1.50", "type": "cpm", "thumbnail": "https://example.com/t.webp", "group": None,
}


def cr_list(make_next_page):
    items = [
        CR_ITEM,
        {**CR_ITEM, "id": "11111111-1111-1111-1111-111111111111", "title": "Private Brand Program", "requiresApplication": True},
        {**CR_ITEM, "id": "22222222-2222-2222-2222-222222222222", "title": "Sold out clips", "availableBudgetRaw": 0},
        {**CR_ITEM, "id": "33333333-3333-3333-3333-333333333333", "title": "Brand UGC Videos",
         "description": "Film yourself using the app. UGC only."},
    ]
    return make_next_page(["$", "div", None, {"campaigns": items}])


def test_contentrewards_discover_parsing(make_next_page):
    cs = contentrewards.parse_discover(cr_list(make_next_page))
    assert len(cs) == 4
    c = next(x for x in cs if x.external_id == CR_ITEM["id"])
    assert c.cpm == 1.5 and c.budget_remaining == pytest.approx(119497.96) and c.budget_total == 120000
    assert c.application_required is False and c.campaign_type == "clipping"
    assert c.platforms == ["instagram", "tiktok", "youtube"]
    assert c.url == "https://contentrewards.com/c/campaigns/20d56579-a0c2-46dd-96d3-3f68df810602"
    assert "#modorips" in c.hashtags
    eligible = {x.title for x in cs if evaluate(x)[0]}
    assert eligible == {"Modo Rips Clipping"}


def test_contentrewards_detail_parsing(make_next_page):
    page = make_next_page([
        {"id": CR_ITEM["id"], "name": "Modo Rips Clipping", "contentTypes": "$5", "status": "active",
         "briefCounts": {"contentRules": 1, "creatorRequirements": 0}},
        {"contentCategories": [], "contentTypes": [{"id": "clipping", "name": "Clipping"}]},
        {"requirement": {"preApproval": False}},
    ])
    info = contentrewards.parse_detail(page)
    assert info["content_types"] == ["clipping"] and info["status"] == "active"
    assert info["creator_requirements"] == 0 and info["pre_approval"] is False
    c = contentrewards.parse_discover(cr_list(make_next_page))[0]
    c.min_followers = None
    contentrewards.apply_detail(c, info)
    assert c.min_followers == 0 and c.campaign_type == "clipping"


def test_vyro_parsing(make_next_page):
    camp = {
        "id": "6b26b7ed6405c0edc0ab6a33", "slug": "tastebuds-monkey", "type": "clipping", "name": "I Cooked For a Monkey",
        "workspace": {"name": "Tastebuds", "image": "https://cdn/x.png"},
        "targeting": {"languages": ["en"], "platforms": ["tiktok", "instagram"]},
        "payoutModel": {"model": "CPM", "payRate": 1, "platformRates": {}},
        "budget": {"value": 15000, "spent": 1566.73, "remaining": 13433.27},
        "requirements": {"text": {"hashtags": ["tastebuds"], "ftcDisclosureHashtags": ["#mrbeastpartner"]},
                         "platformRules": {"requiredTaggedAccounts": {"tiktok": ["tastebuds"]}, "ftcDisclosure": {"tiktok": {"mode": "either"}}},
                         "socialAccount": {"requireFreshProfile": False}, "minViewsPerClip": 5000},
        "status": {"id": "active"}, "isLocked": False,
    }
    locked = {**camp, "id": "aaaaaaaaaaaaaaaaaaaaaaaa", "slug": "locked", "isLocked": True}
    empty = {**camp, "id": "bbbbbbbbbbbbbbbbbbbbbbbb", "slug": "empty", "budget": {"value": 100, "remaining": 0}}
    cs = vyro.parse_campaigns(make_next_page({"campaigns": [camp, locked, empty]}))
    assert len(cs) == 3
    c = next(x for x in cs if x.external_id == camp["id"])
    assert c.campaign_type == "clipping" and c.cpm == 1 and c.budget_remaining == pytest.approx(13433.27)
    assert c.url == "https://vyro.com/campaigns/tastebuds-monkey"
    assert "#mrbeastpartner" in c.hashtags and "@tastebuds" in c.required_mentions and c.disclosure_required
    assert [x.external_id for x in cs if evaluate(x)[0]] == [camp["id"]]


def test_clipster_parsing():
    base = {
        "id": "93f9fcb5", "name": "Suzuki [CLIPPING]", "description": "", "status": "CAMPAIGN_STATUS_ACTIVE",
        "type": "CAMPAIGN_TYPE_CLIPPING", "is_application_only": False, "is_discord_exclusive": False,
        "max_earnings": "1920", "rate_per_one_thousand_views": "3", "minimum_followers": None,
        "allowed_platforms": ["SOCIAL_MEDIA_PLATFORM_INSTAGRAM"], "statistics": {"potential_earnings": "246.38"},
        "guidelines": [{"kind": "DO", "content": "CAPTIONS MUST SAY #AD"}], "caption_requirements": {"required_tags": ["suzuki"]},
        "pay_summary": {"mode": "CPM_ONLY"},
    }
    data = {"success": True, "data": {"campaigns": [
        base,
        {**base, "id": "f1", "minimum_followers": 1000},
        {**base, "id": "m1", "type": "CAMPAIGN_TYPE_MUSIC"},
        {**base, "id": "u1", "type": "CAMPAIGN_TYPE_UGC"},
        {**base, "id": "a1", "is_application_only": True},
    ]}, "metadata": {"pagination": {"page": 1, "total_pages": 1}}}
    cs = clipster.parse_page(data)
    c = cs[0]
    assert c.cpm == 3 and c.min_followers == 0 and c.platforms == ["instagram"]
    assert c.budget_remaining == pytest.approx(1920 - 246.38) and c.disclosure_required
    assert c.hashtags == ["#suzuki"]
    assert [x.external_id for x in cs if evaluate(x)[0]] == ["93f9fcb5"]


def test_promotefun_parsing():
    cs = promotefun.parse_items([
        {"_id": "jx7", "title": "Movie Trailer ", "costPer1kViews": 2.5, "acceptedPlatforms": ["instagram"], "totalBudget": 2400.0},
        {"_id": "jx8", "title": "Brand UGC shoot", "description": "Film yourself with the product", "costPer1kViews": 4, "totalBudget": 100},
    ])
    assert cs[0].title == "Movie Trailer" and cs[0].cpm == 2.5 and cs[0].url.endswith("/campaigns/jx7")
    assert evaluate(cs[0])[0]
    assert cs[1].campaign_type == "ugc" and not evaluate(cs[1])[0]


CLIPPINGNET_HTML = """
<a href="/c/plaqueboymax-x-clipping"><div>PlaqueBoyMax</div><div>CLIPPING CAMPAIGN</div><div>Live</div>
<div>Pays</div><div>$100</div><div>/ 100K</div><div>+ $4,000 in pools</div></a>
<a href="/c/kick-clipping"><div>Kick Clipping</div><div>CLIPPING CAMPAIGN</div><div>Live</div><div>Private campaign</div>
<div>Pays $10 to $300 / 100K</div></a>
<a href="/c/discover">Discover</a>
"""


def test_clippingnet_html_parsing():
    cs = clippingnet.parse_html(CLIPPINGNET_HTML)
    by = {c.external_id: c for c in cs}
    assert set(by) == {"plaqueboymax-x-clipping", "kick-clipping"}
    assert by["plaqueboymax-x-clipping"].cpm == pytest.approx(1.0)  # $100 per 100K = $1/1K
    assert by["plaqueboymax-x-clipping"].campaign_type == "clipping"
    assert by["kick-clipping"].application_required is True
    assert evaluate(by["plaqueboymax-x-clipping"])[0] and not evaluate(by["kick-clipping"])[0]


VERCEL_WALL = "<html><head><title>Vercel Security Checkpoint</title></head><body>We're verifying your browser</body></html>"


def test_bot_wall_is_reported_not_bypassed(monkeypatch):
    calls = {"browser": 0}
    monkeypatch.setattr(fetch, "http_get", lambda url, timeout=25, headers=None: (429, VERCEL_WALL))

    def no_browser(*a, **k):
        calls["browser"] += 1
        raise AssertionError("browser must not be used to get past a bot wall")

    monkeypatch.setattr(fetch, "browser_get", no_browser)
    monkeypatch.setattr(clippingnet, "http_page", fetch.http_page)
    res = clippingnet.ClippingNetAdapter().fetch()
    assert res.state == "blocked" and "Vercel" in res.message and "Import" in res.message
    assert calls["browser"] == 0
    for mod in (contentrewards, vyro, generic):
        monkeypatch.setattr(mod, "http_page", fetch.http_page)
        monkeypatch.setattr(mod, "browser_get", no_browser)
    assert contentrewards.ContentRewardsAdapter(enrich=False).fetch().state == "blocked"
    assert vyro.VyroAdapter().fetch().state == "blocked"
    assert generic.GenericAdapter({"url": "https://x.example/c"}).fetch().state == "blocked"
    assert calls["browser"] == 0


def test_cloudflare_challenge_detection():
    assert fetch.is_blocked(403, "<title>Just a moment...</title><script src='/cdn-cgi/challenge-platform/'>")
    assert fetch.is_blocked(200, "<html>Attention Required! | Cloudflare</html>")
    assert not fetch.is_blocked(200, "<html>" + "x" * 70000 + "</html>")


def test_one_failing_adapter_never_raises():
    class Boom(BUILTIN["vyro"]):
        def fetch(self):
            raise RuntimeError("kaboom")

    res = run_adapter(Boom())
    assert res.state == "error" and "kaboom" in res.message


def test_generic_json_rss_html():
    data = {"data": {"items": [
        {"id": 1, "name": "Stream clips", "rate": "$2", "budget": 500, "url": "/c/1", "minimum_followers": 0, "type": "clipping"},
        {"id": 2, "name": "UGC promo", "rate": 3, "budget": 0, "url": "/c/2"},
    ]}}
    cs = generic.from_json("custom_x", data, "https://site.example/list")
    assert len(cs) == 2 and cs[0].url == "https://site.example/c/1" and cs[0].cpm == 2
    rss = """<?xml version="1.0"?><rss><channel><item><title>New clipping campaign $1.5 per 1k views</title>
    <link>https://a.example/c/9</link><description>Clip podcast highlights #pod</description></item></channel></rss>"""
    rs = generic.from_rss("custom_r", rss)
    assert rs[0].cpm == 1.5 and rs[0].campaign_type == "clipping" and "#pod" in rs[0].hashtags
    hs = generic.from_html("custom_h", '<a href="/campaigns/77">Gaming clips - $3 CPM</a><a href="/about">About</a>', "https://h.example/")
    assert len(hs) == 1 and hs[0].cpm == 3 and hs[0].url == "https://h.example/campaigns/77"


def test_build_adapters_respects_toggles():
    names = [a.name for a in build_adapters({"adapters": {"vyro": False}, "custom_sources": [{"id": "abc", "url": "https://z.example"}]})]
    assert "vyro" not in names and "contentrewards" in names and "custom_abc" in names


def test_campaign_roundtrip_json():
    c = contentrewards.parse_discover(cr_list(__import__("tests.conftest", fromlist=["next_page"]).next_page))[0]
    d = json.loads(json.dumps(c.to_dict()))
    assert d["key"] == f"contentrewards:{CR_ITEM['id']}"
