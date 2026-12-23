"""SQLite store: campaigns (dedup + ping bookkeeping), adapter health,
campaign presets, rendered clip library, saved social accounts."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .paths import data_dir

_LOCK = threading.RLock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS campaigns (
    key TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    external_id TEXT NOT NULL,
    title TEXT,
    data TEXT NOT NULL,
    eligible INTEGER NOT NULL DEFAULT 0,
    reasons TEXT NOT NULL DEFAULT '[]',
    first_seen REAL NOT NULL,
    last_seen REAL NOT NULL,
    notified_at REAL,
    enriched_at REAL,
    present INTEGER NOT NULL DEFAULT 1,
    manual INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_campaigns_source ON campaigns(source);
CREATE TABLE IF NOT EXISTS adapter_status (
    source TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    message TEXT,
    method TEXT,
    count INTEGER DEFAULT 0,
    eligible_count INTEGER DEFAULT 0,
    last_run REAL,
    last_ok REAL,
    baselined INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS presets (
    id TEXT PRIMARY KEY,
    data TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS clips (
    id TEXT PRIMARY KEY,
    project_id TEXT,
    path TEXT NOT NULL,
    data TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS accounts (
    id TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    handle TEXT NOT NULL COLLATE NOCASE,
    name TEXT NOT NULL DEFAULT '',
    browser TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    last_opened_at REAL,
    UNIQUE(platform, handle)
);
"""


def db_path() -> Path:
    return data_dir() / "clipengine.db"


@contextmanager
def connect(path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    with _LOCK:
        conn = sqlite3.connect(str(path or db_path()), timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.executescript(SCHEMA)
            yield conn
            conn.commit()
        finally:
            conn.close()


# ---------------------------------------------------------------- campaigns
def upsert_campaigns(source: str, campaigns: List[Dict[str, Any]], evaluations: Dict[str, Tuple[bool, List[str]]],
                     baseline_silent: bool = True, mark_missing: bool = True) -> Dict[str, Any]:
    """Store a poll result. Returns {"new": [...], "to_notify": [...], "baseline": bool}.

    A campaign is pinged exactly once: the first time it is seen *eligible*
    (notified_at is then stamped). On an adapter's very first successful poll
    the current eligible set is stamped silently so you don't get 80 pings.
    """
    now = time.time()
    new_keys, to_notify = [], []
    with connect() as conn:
        row = conn.execute("SELECT baselined FROM adapter_status WHERE source=?", (source,)).fetchone()
        baselined = bool(row and row["baselined"])
        seen = []
        for c in campaigns:
            key = c["key"]
            seen.append(key)
            ok, reasons = evaluations.get(key, (False, ["not evaluated"]))
            existing = conn.execute("SELECT notified_at, manual FROM campaigns WHERE key=?", (key,)).fetchone()
            if existing is None:
                new_keys.append(key)
                conn.execute(
                    "INSERT INTO campaigns(key, source, external_id, title, data, eligible, reasons, first_seen, last_seen, present)"
                    " VALUES (?,?,?,?,?,?,?,?,?,1)",
                    (key, source, c["external_id"], c.get("title"), json.dumps(c), int(ok), json.dumps(reasons), now, now))
                notified = None
            else:
                conn.execute(
                    "UPDATE campaigns SET title=?, data=?, eligible=?, reasons=?, last_seen=?, present=1 WHERE key=?",
                    (c.get("title"), json.dumps(c), int(ok), json.dumps(reasons), now, key))
                notified = existing["notified_at"]
            if ok and notified is None:
                to_notify.append(c)
        if mark_missing and seen:
            q = ",".join("?" * len(seen))
            conn.execute(f"UPDATE campaigns SET present=0 WHERE source=? AND manual=0 AND key NOT IN ({q})", (source, *seen))
        is_baseline = (not baselined) and baseline_silent
        for c in to_notify:
            conn.execute("UPDATE campaigns SET notified_at=? WHERE key=?", (now, c["key"]))
    return {"new": new_keys, "to_notify": [] if is_baseline else to_notify,
            "baseline": is_baseline, "baseline_count": len(to_notify) if is_baseline else 0}


def mark_enriched(key: str) -> None:
    with connect() as conn:
        conn.execute("UPDATE campaigns SET enriched_at=? WHERE key=?", (time.time(), key))


def enriched_keys(source: str, max_age_s: float = 86400) -> Dict[str, Dict]:
    """key -> stored data for campaigns enriched recently (reuse detail fetches)."""
    cutoff = time.time() - max_age_s
    with connect() as conn:
        rows = conn.execute("SELECT key, data FROM campaigns WHERE source=? AND enriched_at > ?", (source, cutoff)).fetchall()
    return {r["key"]: json.loads(r["data"]) for r in rows}


def list_campaigns(eligible_only: bool = False, include_missing: bool = False, q: str = "", source: str = "",
                   limit: int = 500) -> List[Dict[str, Any]]:
    sql = "SELECT * FROM campaigns WHERE 1=1"
    args: List[Any] = []
    if eligible_only:
        sql += " AND eligible=1"
    if not include_missing:
        sql += " AND (present=1 OR manual=1)"
    if source:
        sql += " AND source=?"
        args.append(source)
    if q:
        sql += " AND (lower(title) LIKE ? OR lower(data) LIKE ?)"
        args += [f"%{q.lower()}%", f"%{q.lower()}%"]
    sql += " ORDER BY first_seen DESC LIMIT ?"
    args.append(limit)
    with connect() as conn:
        rows = conn.execute(sql, args).fetchall()
    out = []
    for r in rows:
        d = json.loads(r["data"])
        d.update({"eligible": bool(r["eligible"]), "reasons": json.loads(r["reasons"]), "first_seen": r["first_seen"],
                  "last_seen": r["last_seen"], "notified_at": r["notified_at"], "present": bool(r["present"]),
                  "manual": bool(r["manual"])})
        out.append(d)
    return out


def get_campaign(key: str) -> Optional[Dict[str, Any]]:
    with connect() as conn:
        r = conn.execute("SELECT * FROM campaigns WHERE key=?", (key,)).fetchone()
    if not r:
        return None
    d = json.loads(r["data"])
    d.update({"eligible": bool(r["eligible"]), "reasons": json.loads(r["reasons"]), "first_seen": r["first_seen"],
              "notified_at": r["notified_at"], "manual": bool(r["manual"])})
    return d


def save_manual_campaign(c: Dict[str, Any], ok: bool, reasons: List[str]) -> None:
    now = time.time()
    with connect() as conn:
        conn.execute(
            "INSERT INTO campaigns(key, source, external_id, title, data, eligible, reasons, first_seen, last_seen, present, manual, notified_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,1,1,?) ON CONFLICT(key) DO UPDATE SET data=excluded.data, title=excluded.title,"
            " eligible=excluded.eligible, reasons=excluded.reasons, last_seen=excluded.last_seen, manual=1",
            (c["key"], c["source"], c["external_id"], c.get("title"), json.dumps(c), int(ok), json.dumps(reasons), now, now, now))


def delete_campaign(key: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM campaigns WHERE key=?", (key,))


def reevaluate_all(evaluate_fn) -> int:
    """Re-run filters over stored campaigns (after the user edits filters)."""
    n = 0
    with connect() as conn:
        rows = conn.execute("SELECT key, data FROM campaigns").fetchall()
        for r in rows:
            ok, reasons = evaluate_fn(json.loads(r["data"]))
            conn.execute("UPDATE campaigns SET eligible=?, reasons=? WHERE key=?", (int(ok), json.dumps(reasons), r["key"]))
            n += 1
    return n


# ---------------------------------------------------------------- adapters
def set_adapter_status(source: str, state: str, message: str = "", method: str = "", count: int = 0,
                       eligible_count: int = 0, baselined: Optional[bool] = None) -> None:
    now = time.time()
    with connect() as conn:
        conn.execute(
            "INSERT INTO adapter_status(source, state, message, method, count, eligible_count, last_run, last_ok, baselined)"
            " VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(source) DO UPDATE SET state=excluded.state, message=excluded.message,"
            " method=excluded.method, count=excluded.count, eligible_count=excluded.eligible_count, last_run=excluded.last_run,"
            " last_ok=COALESCE(excluded.last_ok, adapter_status.last_ok)",
            (source, state, message[:500], method, count, eligible_count, now, now if state == "ok" else None, 0))
        if baselined is not None:
            conn.execute("UPDATE adapter_status SET baselined=? WHERE source=?", (int(baselined), source))


def adapter_statuses() -> Dict[str, Dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM adapter_status").fetchall()
    return {r["source"]: dict(r) for r in rows}


# ---------------------------------------------------------------- presets
def list_presets() -> List[Dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute("SELECT data FROM presets ORDER BY updated_at DESC").fetchall()
    return [json.loads(r["data"]) for r in rows]


def get_preset(pid: str) -> Optional[Dict[str, Any]]:
    with connect() as conn:
        r = conn.execute("SELECT data FROM presets WHERE id=?", (pid,)).fetchone()
    return json.loads(r["data"]) if r else None


def save_preset(p: Dict[str, Any]) -> Dict[str, Any]:
    p = dict(p)
    p.setdefault("id", uuid.uuid4().hex[:10])
    with connect() as conn:
        conn.execute("INSERT INTO presets(id, data, updated_at) VALUES (?,?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data,"
                     " updated_at=excluded.updated_at", (p["id"], json.dumps(p), time.time()))
    return p


def delete_preset(pid: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM presets WHERE id=?", (pid,))


# ---------------------------------------------------------------- clips
def add_clip(project_id: str, path: str, data: Dict[str, Any]) -> Dict[str, Any]:
    cid = uuid.uuid4().hex[:12]
    with connect() as conn:
        conn.execute("INSERT INTO clips(id, project_id, path, data, created_at) VALUES (?,?,?,?,?)",
                     (cid, project_id, path, json.dumps(data), time.time()))
    return {"id": cid, "project_id": project_id, "path": path, **data}


def list_clips(limit: int = 500) -> List[Dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM clips ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    out = []
    for r in rows:
        d = json.loads(r["data"])
        d.update({"id": r["id"], "project_id": r["project_id"], "path": r["path"], "created_at": r["created_at"],
                  "exists": Path(r["path"]).exists()})
        out.append(d)
    return out


def get_clip(cid: str) -> Optional[Dict[str, Any]]:
    with connect() as conn:
        r = conn.execute("SELECT * FROM clips WHERE id=?", (cid,)).fetchone()
    if not r:
        return None
    d = json.loads(r["data"])
    d.update({"id": r["id"], "project_id": r["project_id"], "path": r["path"], "created_at": r["created_at"]})
    return d


def delete_clip(cid: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM clips WHERE id=?", (cid,))


# ---------------------------------------------------------------- accounts
def list_accounts() -> List[Dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM accounts ORDER BY platform, created_at").fetchall()
    return [dict(r) for r in rows]


def get_account(aid: str) -> Optional[Dict[str, Any]]:
    with connect() as conn:
        r = conn.execute("SELECT * FROM accounts WHERE id=?", (aid,)).fetchone()
    return dict(r) if r else None


def save_account(aid: Optional[str], fields: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Insert (aid None) or update. Returns None if that platform + handle is already saved."""
    f = {k: fields[k] for k in ("platform", "handle", "name", "browser") if k in fields}
    try:
        with connect() as conn:
            if aid is None:
                aid = uuid.uuid4().hex[:12]
                f |= {"id": aid, "created_at": time.time()}
                conn.execute(f"INSERT INTO accounts({', '.join(f)}) VALUES ({', '.join('?' * len(f))})", tuple(f.values()))
            else:
                conn.execute(f"UPDATE accounts SET {', '.join(k + '=?' for k in f)} WHERE id=?", (*f.values(), aid))
    except sqlite3.IntegrityError:
        return None
    return get_account(aid)


def touch_account(aid: str) -> None:
    with connect() as conn:
        conn.execute("UPDATE accounts SET last_opened_at=? WHERE id=?", (time.time(), aid))


def delete_account(aid: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM accounts WHERE id=?", (aid,))
