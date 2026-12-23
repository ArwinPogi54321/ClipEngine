"""Background job runner with progress, logs and cancellation.

Analysis jobs and render jobs run on separate single-worker pools so a long
render never blocks transcription of the next video (and the GPU isn't
oversubscribed)."""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from . import events
from .ffmpeg_utils import CancelledError


class Job:
    def __init__(self, kind: str, title: str, meta: Optional[Dict[str, Any]] = None) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.title = title
        self.meta = meta or {}
        self.status = "queued"  # queued | running | done | error | cancelled
        self.progress = 0.0
        self.message = "Queued"
        self.logs: List[str] = []
        self.result: Any = None
        self.error: Optional[str] = None
        self.created_at = time.time()
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.cancel_event = threading.Event()
        self._last_emit = 0.0

    def log(self, line: str) -> None:
        self.logs.append(f"{time.strftime('%H:%M:%S')} {line}")
        del self.logs[:-500]
        events.publish("job.log", {"id": self.id, "line": self.logs[-1]})

    def set_progress(self, p: float, msg: str = "") -> None:
        self.progress = max(0.0, min(1.0, float(p)))
        if msg:
            self.message = msg
        now = time.time()
        if now - self._last_emit > 0.25 or self.progress >= 1.0:
            self._last_emit = now
            events.publish("job.progress", self.summary())

    def summary(self) -> Dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "title": self.title, "status": self.status,
                "progress": round(self.progress, 4), "message": self.message, "error": self.error,
                "created_at": self.created_at, "started_at": self.started_at, "finished_at": self.finished_at,
                "meta": self.meta}

    def detail(self) -> Dict[str, Any]:
        return {**self.summary(), "logs": self.logs[-300:], "result": self.result}


class JobManager:
    def __init__(self) -> None:
        self.jobs: Dict[str, Job] = {}
        self.pools = {"analyze": ThreadPoolExecutor(1, thread_name_prefix="analyze"),
                      "render": ThreadPoolExecutor(1, thread_name_prefix="render")}
        self._lock = threading.Lock()

    def submit(self, kind: str, title: str, fn: Callable[[Job], Any], meta: Optional[Dict[str, Any]] = None,
               pool: Optional[str] = None) -> Job:
        job = Job(kind, title, meta)
        with self._lock:
            self.jobs[job.id] = job
            # keep memory bounded
            if len(self.jobs) > 300:
                for old in sorted(self.jobs.values(), key=lambda j: j.created_at)[:50]:
                    if old.status in ("done", "error", "cancelled"):
                        self.jobs.pop(old.id, None)
        events.publish("job.created", job.summary())
        self.pools[pool or ("render" if kind == "render" else "analyze")].submit(self._run, job, fn)
        return job

    def _run(self, job: Job, fn: Callable[[Job], Any]) -> None:
        if job.cancel_event.is_set():
            job.status = "cancelled"
            job.message = "Cancelled"
            events.publish("job.finished", job.summary())
            return
        job.status = "running"
        job.started_at = time.time()
        events.publish("job.progress", job.summary())
        try:
            job.result = fn(job)
            job.status = "done"
            job.progress = 1.0
            if job.message in ("Queued", ""):
                job.message = "Done"
        except CancelledError:
            job.status = "cancelled"
            job.message = "Cancelled"
        except Exception as e:  # noqa: BLE001
            job.status = "error"
            job.error = f"{type(e).__name__}: {e}"
            job.message = "Failed"
            job.log(traceback.format_exc()[-2000:])
        job.finished_at = time.time()
        events.publish("job.finished", job.detail() if job.status == "done" else job.summary())

    def get(self, jid: str) -> Optional[Job]:
        return self.jobs.get(jid)

    def list(self) -> List[Dict[str, Any]]:
        return [j.summary() for j in sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)]

    def cancel(self, jid: str) -> bool:
        j = self.jobs.get(jid)
        if not j or j.status in ("done", "error", "cancelled"):
            return False
        j.cancel_event.set()
        if j.status == "queued":
            j.status = "cancelled"
            j.message = "Cancelled"
        return True


JOBS = JobManager()
