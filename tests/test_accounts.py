"""Saved accounts: storage, safe migration, and the browser launcher's safety rules."""
import sqlite3

import pytest
from fastapi.testclient import TestClient

from clipengine import accounts, db


@pytest.fixture
def client():
    from clipengine.server import app
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        yield c


@pytest.fixture
def launched(monkeypatch, tmp_path):
    """Pretend Chrome and Edge are installed and record launches instead of starting them."""
    exes = {}
    for b in ("chrome", "edge"):
        exes[b] = tmp_path / f"{b}.exe"
        exes[b].write_bytes(b"")
    monkeypatch.setattr(accounts, "installed_browsers", lambda: dict(exes))
    calls = []
    monkeypatch.setattr(accounts.subprocess, "Popen", lambda cmd, **kw: calls.append((cmd, kw)))
    return calls


def add(client, platform="tiktok", handle="@myclips", **kw):
    r = client.post("/api/accounts", json={"platform": platform, "handle": handle, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def test_no_accounts_is_fine(client):
    assert client.get("/api/accounts").json()["accounts"] == []


def test_existing_database_keeps_its_data():
    """A database from before this feature gains the table and loses nothing."""
    old = db.SCHEMA.split("CREATE TABLE IF NOT EXISTS accounts")[0]
    conn = sqlite3.connect(db.db_path())
    conn.executescript(old)
    conn.execute("INSERT INTO presets VALUES ('p1', '{\"id\": \"p1\", \"name\": \"Kept\"}', 1)")
    conn.execute("INSERT INTO clips VALUES ('c1', 'proj', 'x.mp4', '{\"metadata\": {}}', 1)")
    conn.commit()
    conn.close()
    assert db.list_accounts() == []
    assert db.get_preset("p1")["name"] == "Kept" and db.get_clip("c1")["project_id"] == "proj"


def test_add_edit_remove(client):
    a = add(client, name="Gaming")
    assert a["handle"] == "myclips" and a["last_opened_at"] is None
    b = client.put(f"/api/accounts/{a['id']}", json={"handle": "newname", "platform": "youtube"}).json()
    assert b["handle"] == "newname" and b["name"] == "Gaming" and b["platform"] == "tiktok"
    assert client.delete(f"/api/accounts/{a['id']}").status_code == 200
    assert client.get("/api/accounts").json()["accounts"] == []
    assert client.delete(f"/api/accounts/{a['id']}").status_code == 404


def test_same_handle_only_once_per_platform(client):
    add(client)
    assert client.post("/api/accounts", json={"platform": "tiktok", "handle": "MyClips"}).status_code == 400
    other = add(client, platform="instagram")
    add(client, handle="second")
    assert len(client.get("/api/accounts").json()["accounts"]) == 3
    assert other["handle"] == "myclips"


@pytest.mark.parametrize("body", [
    {"platform": "facebook", "handle": "a"},
    {"platform": "tiktok", "handle": ""},
    {"platform": "tiktok", "handle": "a b"},
    {"platform": "tiktok", "handle": "../../x"},
    {"platform": "tiktok", "handle": "a\n--flag"},
    {"platform": "tiktok", "handle": "a", "browser": "C:\\evil.exe"},
])
def test_bad_input_is_rejected(client, body):
    assert client.post("/api/accounts", json=body).status_code == 400
    assert db.list_accounts() == []


def test_open_uses_official_page_and_own_profile(client, launched, isolated_home):
    a, b = add(client), add(client, platform="youtube", browser="edge")
    # extra fields from the caller must not change what is launched
    r = client.post(f"/api/accounts/{a['id']}/open", json={"url": "https://evil.test", "args": ["--x"]})
    assert r.status_code == 200, r.text
    assert client.post(f"/api/accounts/{b['id']}/open").status_code == 200
    (cmd1, kw1), (cmd2, _) = launched
    assert isinstance(cmd1, list) and not kw1.get("shell")
    assert cmd1[0].endswith("chrome.exe") and cmd1[-1] == "https://www.tiktok.com/login"
    assert cmd2[0].endswith("edge.exe") and cmd2[-1] == "https://www.youtube.com/channel_switcher"
    assert "evil" not in " ".join(cmd1) and "--x" not in cmd1
    root = isolated_home / "data" / "browser_profiles"
    assert cmd1[1] == f"--user-data-dir={root / a['id'] / 'chrome'}"
    assert cmd2[1] == f"--user-data-dir={root / b['id'] / 'edge'}"
    saved = {x["id"]: x for x in client.get("/api/accounts").json()["accounts"]}
    assert saved[a["id"]]["last_opened_at"] and saved[a["id"]]["browser"] == "chrome"


def test_other_websites_cannot_open_a_browser(client, launched):
    url = f"/api/accounts/{add(client)['id']}/open"
    for headers in ({"Origin": "https://evil.test"}, {"Origin": "null"}, {"Host": "evil.test"},
                    {"Host": "evil.test", "Origin": "http://evil.test"}, {"Origin": "http://127.0.0.1.evil.test"}):
        assert client.post(url, headers=headers).status_code == 403, headers
    assert launched == []
    assert client.post(url, headers={"Origin": "http://127.0.0.1:8765"}).status_code == 200


def test_open_explains_a_missing_browser(client, launched, monkeypatch):
    a = add(client, browser="brave")
    r = client.post(f"/api/accounts/{a['id']}/open")
    assert r.status_code == 400 and "Brave" in r.json()["detail"]
    monkeypatch.setattr(accounts, "installed_browsers", lambda: {})
    assert client.post(f"/api/accounts/{add(client, handle='x')['id']}/open").status_code == 400
    assert client.post("/api/accounts/nope/open").status_code == 404
    assert launched == []


def test_remove_deletes_only_that_sign_in(client, launched, isolated_home):
    a, b = add(client), add(client, handle="other")
    for x in (a, b):
        client.post(f"/api/accounts/{x['id']}/open")
    root = isolated_home / "data" / "browser_profiles"
    assert client.delete(f"/api/accounts/{a['id']}").status_code == 200
    assert [p.name for p in root.iterdir()] == [b["id"]]


def test_remove_waits_while_its_window_is_open(client, launched, monkeypatch, isolated_home):
    a = add(client)
    client.post(f"/api/accounts/{a['id']}/open")

    def locked(self, target):
        raise PermissionError("in use")
    monkeypatch.setattr(accounts.Path, "rename", locked)
    r = client.delete(f"/api/accounts/{a['id']}")
    assert r.status_code == 400 and "Close" in r.json()["detail"]
    assert db.get_account(a["id"]) and (isolated_home / "data" / "browser_profiles" / a["id"]).exists()
