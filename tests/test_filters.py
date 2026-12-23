import pytest

from clipengine.radar.filters import DEFAULT_FILTERS, evaluate
from clipengine.radar.models import Campaign, classify_type, parse_cpm, parse_followers


def camp(**kw) -> Campaign:
    base = dict(source="t", external_id="1", title="Podcast Clipping Campaign", campaign_type="clipping", cpm=1.5,
                budget_total=1000, budget_remaining=500, min_followers=0, application_required=False,
                status="active", platforms=["tiktok", "instagram"])
    base.update(kw)
    return Campaign(**base)


def test_open_no_follower_clipping_campaign_passes():
    ok, reasons = evaluate(camp())
    assert ok and reasons == []


@pytest.mark.parametrize("kw,fragment", [
    ({"min_followers": 1000}, "followers"),
    ({"min_followers": 1}, "followers"),
    ({"application_required": True}, "application"),
    ({"budget_remaining": 0}, "no budget"),
    ({"budget_remaining": -5}, "no budget"),
    ({"campaign_type": "ugc"}, "type is ugc"),
    ({"campaign_type": "music"}, "type is music"),
    ({"status": "ended"}, "status"),
    ({"status": "paused"}, "status"),
])
def test_exclusions(kw, fragment):
    ok, reasons = evaluate(camp(**kw))
    assert not ok
    assert any(fragment in r for r in reasons), reasons


def test_zero_remaining_beats_positive_total():
    ok, _ = evaluate(camp(budget_total=50000, budget_remaining=0))
    assert not ok


def test_unknown_fields_lenient_vs_strict():
    c = camp(min_followers=None, application_required=None, campaign_type="unknown", status="unknown",
             budget_remaining=None, budget_total=None)
    assert evaluate(c, {"treat_unknown_as_pass": True})[0]
    ok, reasons = evaluate(c, {"treat_unknown_as_pass": False})
    assert not ok and len(reasons) >= 4


def test_total_budget_used_when_remaining_unknown():
    assert evaluate(camp(budget_remaining=None, budget_total=2400))[0]
    assert not evaluate(camp(budget_remaining=None, budget_total=0))[0]


def test_optional_filters():
    assert not evaluate(camp(cpm=0.5), {"min_cpm": 1.0})[0]
    assert evaluate(camp(cpm=2.0), {"min_cpm": 1.0})[0]
    assert not evaluate(camp(platforms=["youtube"]), {"platforms": ["tiktok"]})[0]
    assert evaluate(camp(platforms=["youtube", "tiktok"]), {"platforms": ["tiktok"]})[0]
    assert evaluate(camp(), {"keywords": ["podcast"]})[0]
    assert not evaluate(camp(), {"keywords": ["gaming"]})[0]
    assert not evaluate(camp(), {"exclude_keywords": ["podcast"]})[0]


def test_follower_threshold_is_editable():
    assert evaluate(camp(min_followers=500), {"max_min_followers": 1000})[0]
    assert not evaluate(camp(min_followers=5000), {"max_min_followers": 1000})[0]


def test_types_filter_editable():
    assert evaluate(camp(campaign_type="ugc"), {"campaign_types": ["clipping", "ugc"]})[0]
    assert evaluate(camp(campaign_type="ugc"), {"campaign_types": []})[0]


def test_defaults_match_spec():
    assert DEFAULT_FILTERS["max_min_followers"] == 0
    assert DEFAULT_FILTERS["require_no_application"] is True
    assert DEFAULT_FILTERS["campaign_types"] == ["clipping"]
    assert DEFAULT_FILTERS["require_budget"] and DEFAULT_FILTERS["require_active"]


@pytest.mark.parametrize("title,desc,expected", [
    ("Podcast Clipping Campaign", "Clip the best moments", "clipping"),
    ("Brand UGC", "Film yourself unboxing the product", "ugc"),
    ("New Song Promo", "Use the official sound in your video", "music"),
    ("Streamer highlights", "post highlights from the stream", "clipping"),
    ("Mystery", "", "unknown"),
])
def test_classify_type(title, desc, expected):
    assert classify_type(title, desc) == expected


def test_parsers():
    assert parse_followers("Must have 10k followers") == 10000
    assert parse_followers("1,000+ followers required") == 1000
    assert parse_followers("no requirements") is None
    assert parse_cpm("Pays $2.50 per 1,000 views") == 2.5
    assert parse_cpm("$3 CPM") == 3.0
    assert parse_cpm("$1.5/1k views") == 1.5
