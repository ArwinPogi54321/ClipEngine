"""Background radar: polls every adapter on an interval, stores results,
evaluates filters and fires pings for newly-eligible campaigns."""
from __future__ import annotations

import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from .. import db, events
from ..config import get_settings
from . import notify
from .adapters import build_adapters
from .adapters.base import Adapter, AdapterResult
from .filters import evaluate
from .models import Campaign


def evaluate_dict(d: Dict[str, Any], filters: Optional[Dict] = None):
    f = filters if filters is not None else get_settings()["radar"]["filters"]
    return evaluate(Campaign.from_dict(d), f)


def process_result(res: AdapterResult, filters: Dict, baseline_silent: bool = True, send_pings: bool = True) -> Dict[str, Any]:
    """Persist one adapter result and dispatch pings. Returns a summary."""
    if res.state not in ("ok",) or not res.campaigns:
        db.set_adapter_status(res.source, res.state if res.state != "ok" else "degraded", res.message, res.method, 0, 0)
        return {"source": res.source, "state": res.state, "message": res.message, "count": 0, "new": 0, "notified": 0}
    dicts = [c.to_dict() for c in res.campaigns]
    evals = {d["key"]: evaluate(c, filters) for d, c in zip(dicts, res.campaigns)}
    out = db.upsert_campaigns(res.source, dicts, evals, baseline_silent=baseline_silent)
    eligible = sum(1 for ok, _ in evals.values() if ok)
    db.set_adapter_status(res.source, "ok", res.message, res.method, len(dicts), eligible, baselined=True)
    to_notify = out["to_notify"]
    if to_notify:
        events.publish("campaign.new", {"campaigns": to_notify, "source": res.source})
        if send_pings:
            try:
                notify.send_all(to_notify)
            except Exception:  # noqa: BLE001
                pass
    if out["baseline"]:
        events.publish("radar.baseline", {"source": res.source, "eligible": out["baseline_count"]})
    return {"source": res.source, "state": "ok", "message": res.message, "count": len(dicts), "eligible": eligible,
            "new": len(out["new"]), "notified": len(to_notify), "baseline": out["baseline"]}


def run_adapter(adapter: Adapter) -> AdapterResult:
    try:
        return adapter.fetch()
    except Exception as e:  # noqa: BLE001 - one adapter must never kill the radar
        traceback.print_exc()
        return AdapterResult(adapter.name, state="error", method="none", message=f"{type(e).__name__}: {str(e)[:250]}")


class RadarMonitor:
    def __init__(self) -> None:
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = threading.Lock()
        self.last_poll: Optional[float] = None
        self.next_poll: Optional[float] = None
        self.polling = False
        self.last_summary: List[Dict[str, Any]] = []

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="radar", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def trigger(self) -> None:
        self._wake.set()

    def _loop(self) -> None:
        time.sleep(2)
        while not self._stop.is_set():
            cfg = get_settings()["radar"]
            if cfg.get("enabled", True):
                self.poll_once()
            interval = max(1, int(cfg.get("poll_interval_min", 10))) * 60
            self.next_poll = time.time() + interval
            self._wake.wait(timeout=interval)
            self._wake.clear()

    def poll_once(self, only: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if not self._running.acquire(blocking=False):
            return self.last_summary
        try:
            self.polling = True
            cfg = get_settings()["radar"]
            adapters = build_adapters(cfg)
            if only:
                adapters = [a for a in adapters if a.name in only]
            events.publish("radar.poll_started", {"adapters": [a.name for a in adapters]})
            summaries = []
            # HTTP adapters in parallel; browser work is serialised inside fetch.browser_get
            with ThreadPoolExecutor(max_workers=4) as ex:
                for res in ex.map(run_adapter, adapters):
                    s = process_result(res, cfg["filters"], baseline_silent=cfg.get("baseline_silent", True))
                    summaries.append(s)
                    events.publish("radar.adapter", s)
                    if res.source == "contentrewards":
                        a = next((x for x in adapters if x.name == "contentrewards"), None)
                        for key in getattr(a, "enriched_now", lambda: set())():
                            db.mark_enriched(key)
            self.last_poll = time.time()
            self.last_summary = summaries
            events.publish("radar.poll_finished", {"summary": summaries})
            return summaries
        finally:
            self.polling = False
            self._running.release()

    def status(self) -> Dict[str, Any]:
        return {"running": bool(self._thread and self._thread.is_alive()), "polling": self.polling,
                "last_poll": self.last_poll, "next_poll": self.next_poll, "last_summary": self.last_summary}


MONITOR = RadarMonitor()
