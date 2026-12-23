"""API smoke tests with FastAPI's TestClient (radar thread disabled)."""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    from clipengine.server import app
    with TestClient(app) as c:
        yield c


def test_core_endpoints(client):
    for url in ["/api/ping", "/api/settings", "/api/radar/status", "/api/jobs", "/api/clips", "/api/presets",
                "/api/projects", "/api/radar/adapters", "/api/campaigns", "/api/campaigns?eligible=true"]:
        r = client.get(url)
        assert r.status_code == 200, (url, r.text)
    assert len(client.get("/api/radar/adapters").json()) == 5


def test_health(client):
    h = client.get("/api/health").json()
    assert h["ffmpeg"]["ok"] and h["ffprobe"]["ok"] and h["whisper"]["ok"]
    assert "gpu" in h and "llm" in h


def test_settings_roundtrip_masks_secrets(client):
    r = client.put("/api/settings", json={"llm": {"openai_api_key": "sk-test-1234567890abcd", "provider": "heuristic"},
                                         "radar": {"poll_interval_min": 7}})
    s = r.json()
    assert s["llm"]["openai_api_key"] == "••••abcd" and s["radar"]["poll_interval_min"] == 7
    # sending the masked value back must not overwrite the real key
    client.put("/api/settings", json={"llm": {"openai_api_key": "••••abcd"}})
    from clipengine.config import get_settings
    assert get_settings()["llm"]["openai_api_key"] == "sk-test-1234567890abcd"


def test_manual_import_and_clip_this_preset(client):
    r = client.post("/api/campaigns/import", json={
        "url": "https://example-clipsite.test/c/abc",
        "brief": "Podcast clipping campaign. Pays $2.50 per 1,000 views on TikTok and Reels. Tag @brand, use #brandpod and #ad.",
        "fetch": False})
    assert r.status_code == 200, r.text
    c = r.json()
    assert c["cpm"] == 2.5 and c["eligible"] and "#brandpod" in c["hashtags"] and "@brand" in c["required_mentions"]
    assert c["disclosure_required"] is True and set(c["platforms"]) >= {"tiktok", "instagram"}
    lst = client.get("/api/campaigns?eligible=true").json()
    assert any(x["key"] == c["key"] for x in lst)
    p = client.post("/api/presets/from-campaign", json={"key": c["key"]}).json()
    assert p["campaign_id"] == c["key"] and p["cpm"] == 2.5 and p["disclosure"]["enabled"]
    assert "#brandpod" in p["required_hashtags"]
    # idempotent
    assert client.post("/api/presets/from-campaign", json={"key": c["key"]}).json()["id"] == p["id"]


def test_preset_crud_and_watermark(client):
    p = client.post("/api/presets", json={"name": "X"}).json()
    assert p["watermark"]["position"] == "top-right"
    r = client.post(f"/api/presets/{p['id']}/watermark", files={"file": ("logo.png", b"\x89PNG\r\n\x1a\nfake", "image/png")})
    assert r.status_code == 200 and r.json()["watermark"]["path"].endswith(".png")
    assert client.put(f"/api/presets/{p['id']}", json={"name": "Y"}).json()["name"] == "Y"
    assert client.delete(f"/api/presets/{p['id']}").status_code == 200
    assert client.get("/api/presets").json() == []


def test_custom_source_add_remove(client):
    s = client.post("/api/radar/sources", json={"url": "https://new-clip-site.test/feed.json", "kind": "json"}).json()
    names = [a["name"] for a in client.get("/api/radar/adapters").json()]
    assert f"custom_{s['id']}" in names
    client.delete(f"/api/radar/sources/{s['id']}")
    assert len(client.get("/api/radar/adapters").json()) == 5


def test_filter_change_reevaluates(client):
    client.post("/api/campaigns/import", json={"title": "Cheap clips", "brief": "Clipping. $0.50 per 1k views", "fetch": False})
    assert len(client.get("/api/campaigns?eligible=true").json()) == 1
    client.put("/api/settings", json={"radar": {"filters": {"min_cpm": 1.0}}})
    assert len(client.get("/api/campaigns?eligible=true").json()) == 0


def test_validation_errors(client):
    assert client.post("/api/studio/analyze", json={}).status_code == 400
    assert client.post("/api/studio/render", json={"project_id": "nope", "clips": []}).status_code == 404
    assert client.post("/api/campaigns/import", json={}).status_code == 400
    assert client.get("/api/jobs/missing").status_code == 404


def test_analyze_job_lifecycle(client, tmp_path):
    """Analyze a tiny generated clip through the job API (heuristic, no speech)."""
    import subprocess
    import time
    from clipengine import ffmpeg_utils as ff
    src = tmp_path / "tone.mp4"
    subprocess.run([ff.ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=6",
                    "-f", "lavfi", "-i", "sine=frequency=300:duration=6", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(src)], check=True)
    jid = client.post("/api/studio/analyze", json={"source": str(src), "provider": "heuristic", "min_s": 3, "max_s": 6}).json()["job_id"]
    for _ in range(240):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.5)
    assert j["status"] == "done", j
    proj = j["result"]
    assert proj["highlights"] and client.get(f"/api/projects/{proj['id']}").status_code == 200
    rid = client.post("/api/studio/render", json={"project_id": proj["id"], "clips": [proj["highlights"][0]],
                                                   "layout": "blurred-bg-fit"}).json()["job_ids"][0]
    for _ in range(240):
        j = client.get(f"/api/jobs/{rid}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.5)
    assert j["status"] == "done", j
    assert j["result"]["probe"]["width"] == 1080 and j["result"]["probe"]["height"] == 1920
    clip = client.get("/api/clips").json()[0]
    r = client.get(clip["url"])
    assert r.status_code == 200 and len(r.content) > 10_000


def test_spa_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert client.get("/api/nope").status_code == 404
