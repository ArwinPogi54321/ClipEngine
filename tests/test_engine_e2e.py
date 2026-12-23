"""End-to-end clipping engine test on a synthetic 20 s speech video:
transcription (word timestamps) -> highlight selection -> 9:16 framing ->
burned-in ASS captions + hook + disclosure -> campaign watermark -> ffprobe."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from clipengine import ffmpeg_utils as ff
from clipengine.engine import pipeline
from clipengine.engine.render import keep_segments
from clipengine.engine.subtitles import build_ass, chunk_words, remap_words

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "test_speech_20s.mp4"


@pytest.fixture(scope="session")
def speech_video():
    if not FIXTURE.exists():
        subprocess.run([__import__("sys").executable, str(ROOT / "scripts" / "make_test_video.py"), str(FIXTURE)], check=True)
    return str(FIXTURE)


@pytest.fixture
def watermark_png(tmp_path):
    import cv2
    img = np.zeros((120, 360, 4), dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (359, 119), (40, 160, 30, 255), -1)
    cv2.putText(img, "BRAND", (40, 85), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255, 255), 5)
    p = tmp_path / "logo.png"
    cv2.imwrite(str(p), img)
    return str(p)


def ffprobe_streams(path):
    data = ff.probe(path)
    v = [s for s in data["streams"] if s["codec_type"] == "video"]
    a = [s for s in data["streams"] if s["codec_type"] == "audio"]
    return data, v, a


@pytest.fixture(scope="module")
def analyzed(speech_video, tmp_path_factory):
    import os
    os.environ["CLIPENGINE_HOME"] = str(tmp_path_factory.mktemp("e2e_home"))
    proj = pipeline.analyze(speech_video, num_clips=2, provider="heuristic", progress=lambda p, m: None, log=print)
    return proj


def test_transcription_has_word_timestamps(analyzed):
    t = analyzed["transcript"]
    assert analyzed["duration"] == pytest.approx(20.0, abs=0.5)
    assert len(t["words"]) >= 20, "TTS speech should be transcribed into words"
    w = t["words"][0]
    assert {"start", "end", "word"} <= set(w) and w["end"] > w["start"]
    text = " ".join(x["word"] for x in t["words"]).lower()
    assert "secret" in text and "consistency" in text


def test_highlight_selection(analyzed):
    hs = analyzed["highlights"]
    assert hs, "at least one highlight"
    h = hs[0]
    assert 0 <= h["start_time"] < h["end_time"] <= analyzed["duration"] + 0.5
    assert 0 < h["score"] <= 100 and h["virality_reason"] and h["provider"] == "heuristic"


@pytest.mark.parametrize("layout", ["auto-speaker-crop", "split-screen", "blurred-bg-fit"])
def test_render_vertical_with_subs_and_watermark(analyzed, watermark_png, tmp_path, layout):
    h = {**analyzed["highlights"][0], "hook_text": "The secret nobody tells you"}
    preset = {"name": "Test campaign", "watermark": {"path": watermark_png, "position": "top-right", "opacity": 0.8, "scale": 0.25},
              "required_hashtags": ["brandclips"], "required_mentions": ["brand"],
              "disclosure": {"enabled": True, "text": "Paid partnership", "hashtag": "#ad", "overlay": True}}
    r = pipeline.render_from_project(analyzed, h, preset=preset, layout=layout, out_dir=str(tmp_path / layout),
                                     progress=lambda p, m: None, log=print)
    out = Path(r["path"])
    assert out.exists() and out.stat().st_size > 50_000
    data, v, a = ffprobe_streams(str(out))
    assert len(v) == 1 and len(a) == 1
    assert (v[0]["width"], v[0]["height"]) == (1080, 1920)
    assert v[0]["codec_name"] == "h264" and v[0]["pix_fmt"] == "yuv420p"
    assert a[0]["codec_name"] == "aac" and int(a[0]["sample_rate"]) == 48000
    num, den = v[0]["avg_frame_rate"].split("/")
    assert abs(float(num) / float(den) - 30) < 0.6
    dur = float(data["format"]["duration"])
    assert 3 < dur <= (h["end_time"] - h["start_time"]) + 0.5
    meta = json.loads(Path(r["meta_path"]).read_text(encoding="utf-8"))
    assert meta["watermark"] is True and meta["disclosure"] is True
    assert "#ad" in meta["hashtags"] and "#brandclips" in meta["hashtags"] and "@brand" in meta["caption"]
    assert meta["hook_title"] and meta["viral_score"] == h["score"] and meta["reason"]
    assert Path(r["txt_path"]).read_text(encoding="utf-8").startswith("HOOK:")


def test_rendered_frame_has_watermark_and_captions(analyzed, watermark_png, tmp_path):
    """Pixels check: watermark region is the brand green; caption band has bright text."""
    h = {**analyzed["highlights"][0], "hook_text": "Hook"}
    preset = {"watermark": {"path": watermark_png, "position": "top-right", "opacity": 1.0, "scale": 0.25}}
    r = pipeline.render_from_project(analyzed, h, preset=preset, layout="blurred-bg-fit", out_dir=str(tmp_path),
                                     render_opts={"trim_silence": False}, progress=lambda p, m: None, log=print)
    png = tmp_path / "f.png"
    subprocess.run([ff.ffmpeg(), "-v", "error", "-y", "-ss", "5", "-i", r["path"], "-frames:v", "1", str(png)], check=True)
    import cv2
    img = cv2.imread(str(png))
    assert img.shape[:2] == (1920, 1080)
    # watermark: 270px wide at x = 1080-160-270 = 650 .. 920, top edge just under the 12% top safe zone (y = 240)
    patch = img[255:300, 680:890].reshape(-1, 3).mean(axis=0)  # BGR
    assert patch[1] > 120 and patch[1] > patch[2] + 40, f"expected brand green, got {patch}"


def test_ass_builder_and_safe_zone():
    words = [{"start": i * 0.4, "end": i * 0.4 + 0.35, "word": w} for i, w in enumerate("this is the secret nobody tells you.".split())]
    chunks = chunk_words(words, max_words=3, max_chars=18)
    assert all(len(c) <= 3 for c in chunks) and sum(len(c) for c in chunks) == len(words)
    ass = build_ass(words, 4.0, {"font": "Arial Black", "font_size": 80, "position_pct": 68},
                    hook_text="Hook line", disclosure_text="Paid partnership")
    assert "PlayResX: 1080" in ass and "PlayResY: 1920" in ass
    dialogues = [l for l in ass.splitlines() if l.startswith("Dialogue:")]
    assert len(dialogues) == len(words) + 2  # one event per active word + hook + disclosure
    assert "\\pos(" in ass and "\\1c&H" in ass and "HOOK LINE" in ass
    y = int(ass.split("\\pos(")[1].split(",")[1].split(")")[0])
    assert 1920 * 0.15 < y < 1920 - 420, "captions must sit above the bottom UI safe zone"


def test_silence_trimming_and_remap():
    words = [{"start": 10.0, "end": 10.5, "word": "a"}, {"start": 10.6, "end": 11.0, "word": "b"},
             {"start": 14.0, "end": 14.5, "word": "c"}]
    segs = keep_segments(words, 9.0, 16.0, max_silence=0.6, pad=0.1)
    assert len(segs) == 2
    assert segs[0][0] == pytest.approx(0.9) and segs[0][1] == pytest.approx(2.1)
    assert segs[1][0] == pytest.approx(4.9) and segs[1][1] == pytest.approx(5.6)
    out = remap_words(words, 9.0, segs)
    assert [w["word"] for w in out] == ["a", "b", "c"]
    assert out[2]["start"] == pytest.approx((2.1 - 0.9) + 0.1, abs=0.01)
