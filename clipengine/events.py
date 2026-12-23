"""In-process pub/sub bridging worker threads to SSE clients (asyncio)."""
from __future__ import annotations

import asyncio
import itertools
import json
import threading
import time
from typing import Any, Dict, List, Tuple

_LOCK = threading.Lock()
_SUBS: List[Tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []
_SEQ = itertools.count(1)
_RECENT: List[Dict[str, Any]] = []


def publish(kind: str, data: Dict[str, Any]) -> Dict[str, Any]:
    evt = {"id": next(_SEQ), "type": kind, "ts": time.time(), "data": data}
    with _LOCK:
        _RECENT.append(evt)
        del _RECENT[:-200]
        subs = list(_SUBS)
    for loop, q in subs:
        try:
            loop.call_soon_threadsafe(q.put_nowait, evt)
        except RuntimeError:
            pass
    return evt


def subscribe() -> asyncio.Queue:
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue(maxsize=1000)
    with _LOCK:
        _SUBS.append((loop, q))
    return q


def unsubscribe(q: asyncio.Queue) -> None:
    with _LOCK:
        _SUBS[:] = [(l, x) for (l, x) in _SUBS if x is not q]


def recent(kind: str | None = None, limit: int = 50) -> List[Dict[str, Any]]:
    with _LOCK:
        items = [e for e in _RECENT if kind is None or e["type"] == kind]
    return items[-limit:]


def sse_format(evt: Dict[str, Any]) -> str:
    return f"id: {evt['id']}\nevent: {evt['type']}\ndata: {json.dumps(evt)}\n\n"
