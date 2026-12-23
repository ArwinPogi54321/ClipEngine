from clipengine import db
from clipengine.radar.adapters.base import AdapterResult
from clipengine.radar.filters import evaluate
from clipengine.radar.models import Campaign
from clipengine.radar.monitor import process_result


def C(i, **kw):
    d = dict(source="src", external_id=str(i), title=f"Clipping campaign {i}", campaign_type="clipping", cpm=1.0,
             budget_remaining=100, min_followers=0, application_required=False, status="active")
    d.update(kw)
    return Campaign(**d)


def upsert(cs, baseline_silent=True):
    dicts = [c.to_dict() for c in cs]
    ev = {d["key"]: evaluate(c) for d, c in zip(dicts, cs)}
    out = db.upsert_campaigns("src", dicts, ev, baseline_silent=baseline_silent)
    db.set_adapter_status("src", "ok", baselined=True)
    return out


def test_pings_only_once_per_new_campaign():
    first = upsert([C(1), C(2)], baseline_silent=False)
    assert {c["key"] for c in first["to_notify"]} == {"src:1", "src:2"}
    again = upsert([C(1), C(2)], baseline_silent=False)
    assert again["to_notify"] == [] and again["new"] == []
    third = upsert([C(1), C(2), C(3)], baseline_silent=False)
    assert [c["key"] for c in third["to_notify"]] == ["src:3"]
    assert third["new"] == ["src:3"]


def test_first_poll_is_silent_baseline():
    out = upsert([C(1), C(2), C(3)], baseline_silent=True)
    assert out["baseline"] and out["to_notify"] == [] and out["baseline_count"] == 3
    nxt = upsert([C(1), C(2), C(3), C(4)])
    assert [c["key"] for c in nxt["to_notify"]] == ["src:4"]


def test_ineligible_never_pings_until_it_becomes_eligible():
    upsert([C(0)])  # baseline
    out = upsert([C(0), C(5, min_followers=1000)])
    assert out["to_notify"] == [] and out["new"] == ["src:5"]
    out = upsert([C(0), C(5, min_followers=1000)])
    assert out["to_notify"] == []
    out = upsert([C(0), C(5, min_followers=0)])  # requirement dropped -> ping once
    assert [c["key"] for c in out["to_notify"]] == ["src:5"]
    assert upsert([C(0), C(5, min_followers=0)])["to_notify"] == []


def test_missing_campaigns_hidden_but_kept():
    upsert([C(1), C(2)])
    upsert([C(1)])
    keys = {c["key"] for c in db.list_campaigns()}
    assert keys == {"src:1"}
    assert {c["key"] for c in db.list_campaigns(include_missing=True)} == {"src:1", "src:2"}


def test_process_result_blocked_adapter_does_not_touch_campaigns():
    upsert([C(1)])
    s = process_result(AdapterResult("src", state="blocked", method="http", message="Vercel checkpoint"), {}, send_pings=False)
    assert s["state"] == "blocked"
    assert db.adapter_statuses()["src"]["state"] == "blocked"
    assert [c["key"] for c in db.list_campaigns()] == ["src:1"]


def test_process_result_end_to_end_ping_event():
    from clipengine import events
    process_result(AdapterResult("p", campaigns=[C(1, source="p")]), {}, send_pings=False)  # baseline
    s = process_result(AdapterResult("p", campaigns=[C(1, source="p"), C(2, source="p")]), {}, send_pings=False)
    assert s["notified"] == 1 and s["new"] == 1
    evts = [e for e in events.recent("campaign.new") if e["data"]["source"] == "p"]
    assert evts and evts[-1]["data"]["campaigns"][0]["key"] == "p:2"


def test_reevaluate_after_filter_change():
    upsert([C(1, cpm=0.5), C(2, cpm=3)])
    from clipengine.radar.monitor import evaluate_dict
    db.reevaluate_all(lambda d: evaluate_dict(d, {"min_cpm": 1.0}))
    elig = {c["key"] for c in db.list_campaigns(eligible_only=True)}
    assert elig == {"src:2"}
