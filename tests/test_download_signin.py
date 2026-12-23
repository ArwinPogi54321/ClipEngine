"""YouTube sign-in for age-restricted videos: options passed to yt-dlp, readable errors, cookie upload API."""
import pytest
from fastapi.testclient import TestClient

from clipengine.engine import downloader as dl

AGE_ERR = ("ERROR: [youtube] Tg5z4Pbh3bU: Sign in to confirm your age. This video may be inappropriate for some "
           "users. Use --cookies-from-browser or --cookies for the authentication.")

COOKIES = "\n".join([
    "# Netscape HTTP Cookie File",
    ".youtube.com\tTRUE\t/\tTRUE\t1893456000\tPREF\tf6=40000000",
    ".youtube.com\tTRUE\t/\tTRUE\t1893456000\t__Secure-3PAPISID\tabc/def",
    "#HttpOnly_.youtube.com\tTRUE\t/\tTRUE\t1893456000\tLOGIN_INFO\txyz",
]) + "\n"


def test_cookie_opts():
    assert dl.cookie_opts({}) == {}
    assert dl.cookie_opts({"cookies_from_browser": "Firefox"}) == {"cookiesfrombrowser": ("firefox",)}
    with pytest.raises(dl.SourceUnavailable):
        dl.cookie_opts({"cookies_from_browser": "netscape-navigator"})
    with pytest.raises(dl.SourceUnavailable, match="no longer exists"):
        dl.cookie_opts({"cookies_file": "Z:/nope/cookies.txt"})


def test_cookie_file_wins_over_browser(tmp_path):
    f = tmp_path / "c.txt"
    f.write_text(COOKIES)
    assert dl.cookie_opts({"cookies_file": str(f), "cookies_from_browser": "firefox"}) == {"cookiefile": str(f)}
    assert dl.sign_in_method({"cookies_file": str(f)}) == "cookies.txt"
    assert dl.sign_in_method({"cookies_from_browser": "edge"}) == "edge login"
    assert dl.sign_in_method({}) == "none"


@pytest.mark.parametrize("msg,signed_in,expect", [
    (AGE_ERR, False, "age-restricted"),
    (AGE_ERR, True, "re-export fresh cookies"),
    ("ERROR: Failed to decrypt with DPAPI", False, "encrypts its cookies"),
    ("ERROR: Could not copy Chrome cookie database. See https://github.com/yt-dlp/yt-dlp/issues/7271", False, "locked"),
    ("ERROR: could not find firefox cookies database in C:\\x", False, "isn't installed"),
    ("ERROR: [youtube] abc: Join this channel to get access to members-only content", False, "members only"),
    ("ERROR: [youtube] abc: Private video. Sign in if you've been granted access", False, "private"),
    ("ERROR: [youtube] abc: Sign in to confirm you're not a bot", False, "rate-limiting"),
    ("ERROR: something new", False, "something new"),
])
def test_explain_ytdlp_error(msg, signed_in, expect):
    assert expect in dl.explain_ytdlp_error(msg, signed_in)


def test_download_error_becomes_readable(monkeypatch):
    import yt_dlp

    seen = {}

    class FakeYDL:
        def __init__(self, opts):
            seen.update(opts)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=True, process=True):
            raise yt_dlp.utils.DownloadError(AGE_ERR)

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    with pytest.raises(dl.SourceUnavailable, match="age-restricted.*Settings -> Downloads"):
        dl.fetch_source("https://www.youtube.com/watch?v=Tg5z4Pbh3bU")
    assert "cookiefile" not in seen and "cookiesfrombrowser" not in seen

    from clipengine.config import update_settings
    update_settings({"download": {"cookies_from_browser": "firefox"}})
    r = dl.check_access("https://www.youtube.com/watch?v=Tg5z4Pbh3bU")
    assert r["ok"] is False and r["sign_in"] == "firefox login"
    assert "re-export" in r["error"] and seen["cookiesfrombrowser"] == ("firefox",)


@pytest.fixture
def client():
    from clipengine.server import app
    with TestClient(app) as c:
        yield c


def test_cookie_upload_status_and_remove(client):
    assert client.get("/api/download/sign-in").json()["method"] == "none"

    bad = client.post("/api/download/cookies", files={"file": ("c.txt", b"hello world", "text/plain")})
    assert bad.status_code == 400 and "Not a cookies.txt" in bad.json()["detail"]
    other = client.post("/api/download/cookies",
                        files={"file": ("c.txt", b".example.com\tTRUE\t/\tFALSE\t0\ta\tb\n", "text/plain")})
    assert other.status_code == 400 and "youtube" in other.json()["detail"]

    # CRLF and a missing header line are both normal in exports
    body = COOKIES.replace("# Netscape HTTP Cookie File\n", "").replace("\n", "\r\n").encode()
    r = client.post("/api/download/cookies", files={"file": ("cookies.txt", body, "text/plain")})
    assert r.status_code == 200, r.text
    st = r.json()
    assert st["method"] == "cookies.txt" and st["cookies"] == 3 and st["signed_in"] is True
    assert "abc/def" not in r.text  # cookie values are never echoed back
    from pathlib import Path
    saved = Path(st["cookies_file"])
    assert saved.read_text().startswith("# Netscape HTTP Cookie File\n")
    assert client.get("/api/settings").json()["download"]["cookies_file"] == str(saved)

    r = client.delete("/api/download/cookies")
    assert r.json()["method"] == "none" and not saved.exists()


def test_check_endpoint(client, monkeypatch):
    assert client.post("/api/download/check", json={"url": "not a url"}).status_code == 422
    monkeypatch.setattr(dl, "check_access", lambda url: {"ok": True, "sign_in": "none", "title": "T", "age_limit": 0})
    r = client.post("/api/download/check", json={"url": "https://www.youtube.com/watch?v=x"})
    assert r.json()["title"] == "T"
