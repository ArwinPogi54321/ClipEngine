"""Live probes against the real sites. They must either return campaigns or
degrade gracefully (blocked/degraded/error state) — never raise.

Skip with CLIPENGINE_SKIP_LIVE=1 (e.g. offline CI)."""
import os

import pytest

from clipengine.radar.adapters import BUILTIN
from clipengine.radar.monitor import process_result, run_adapter

pytestmark = [pytest.mark.live, pytest.mark.skipif(bool(os.getenv("CLIPENGINE_SKIP_LIVE")), reason="live probes disabled")]


def test_contentrewards_discover_live():
    a = BUILTIN["contentrewards"](enrich=True)
    a.max_enrich_per_poll = 5
    res = run_adapter(a)
    print(f"\ncontentrewards: state={res.state} method={res.method} n={len(res.campaigns)} msg={res.message}")
    assert res.state in ("ok", "blocked", "degraded", "error")
    if res.state == "ok":
        assert len(res.campaigns) > 0
        c = res.campaigns[0]
        assert c.url.startswith("https://contentrewards.com/c/campaigns/")
        assert c.title and c.budget_total is not None
    else:
        assert res.message  # graceful status for the UI
    summary = process_result(res, {}, send_pings=False)
    assert summary["state"] == res.state


@pytest.mark.parametrize("name", ["vyro", "clipster", "clippingnet", "promotefun"])
def test_other_adapters_live_degrade_gracefully(name):
    res = run_adapter(BUILTIN[name]())
    print(f"\n{name}: state={res.state} method={res.method} n={len(res.campaigns)} msg={res.message[:160]}")
    assert res.state in ("ok", "blocked", "degraded", "error")
    assert res.state != "ok" or len(res.campaigns) > 0
