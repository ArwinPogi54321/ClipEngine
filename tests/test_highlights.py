"""Highlight post-processing: LLM answers are parsed, length-fitted, snapped, and fall back cleanly."""
import json

import pytest

from clipengine.engine import highlights as hl


def _transcript():
    words, t = [], 0.0
    text = ("Here is the secret nobody tells you . Most people quit too early . "
            "Consistency beats talent every single time . Why does it work ? "
            "Because small wins compound into huge results .").split()
    for w in text:
        if w in ".?":
            words[-1]["word"] += w
            t += 0.6
            continue
        words.append({"start": round(t, 2), "end": round(t + 0.35, 2), "word": w, "prob": 0.99})
        t += 0.45
    segs = [{"start": words[0]["start"], "end": words[-1]["end"], "text": " ".join(w["word"] for w in words),
             "words": words}]
    return {"duration": words[-1]["end"] + 0.5, "language": "en", "segments": segs, "words": words}


@pytest.mark.parametrize("st,en,expect", [
    (0, 4.11, (0, 6)),          # too short -> grow the end
    (18, 19.5, (14, 20)),       # too short at the end of media -> grow the start
    (0, 40, (0, 18)),           # too long -> capped
    (5, 12, (5, 12)),           # fine -> untouched
])
def test_fit_duration(st, en, expect):
    assert hl._fit_duration(st, en, 6, 18, 20) == expect


def test_llm_answer_is_parsed_fitted_and_snapped(monkeypatch, tmp_path):
    tr = _transcript()
    answer = {"highlights": [
        {"start_time": 0.1, "end_time": 3.0, "score": 91, "title": "Secret", "hook_title": "The secret",
         "virality_reason": "hook"},
        {"start_time": 5.0, "end_time": 2.0, "score": 50, "title": "backwards"},       # dropped
        {"start_time": "x", "end_time": 9, "score": 50, "title": "garbage"},          # dropped
    ]}
    monkeypatch.setattr(hl, "complete", lambda prompt, provider: "```json\n" + json.dumps(answer) + "\n```")
    monkeypatch.setattr(hl.audio_mod, "energy_envelope", lambda p: {"t": [], "db": [], "z": []})
    monkeypatch.setattr(hl.audio_mod, "window_stats", lambda env, s, e: {"mean_z": 0.0})
    res = hl.find_highlights("x.mp4", tr, num_clips=3, min_s=6, max_s=18, target_s=10, provider="ollama",
                             log=lambda *_: None)
    assert res["provider"] == "ollama" and res["error"] is None
    hs = res["highlights"]
    assert hs and all(6 <= h["end_time"] - h["start_time"] <= 18.5 for h in hs)
    h = next(h for h in hs if h["candidate_source"] == "ollama")   # the one valid LLM pick survives
    # snapped to a sentence start (minus a small lead-in), never mid-word
    assert h["start_time"] <= 0.1 and h["transcript"].startswith("Here is the secret")
    # every clip carries the 6-dimension rubric, a tier and plain-English justifications
    for x in hs:
        v = x["virality"]
        assert set(v) >= {"opening_hook", "viral_pillar", "audio_energy", "narrative_payoff", "pacing_density",
                          "visual_framing", "total"}
        assert v["total"] == x["score"] == sum(v[k] for k in v if k != "total")
        assert x["tier"] in ("ready", "quick_fix", "skip") and len(x["justification"]) == 6


def test_llm_failure_falls_back_to_heuristic(monkeypatch):
    tr = _transcript()

    def boom(prompt, provider):
        raise TimeoutError("read timed out")

    monkeypatch.setattr(hl, "complete", boom)
    monkeypatch.setattr(hl.audio_mod, "energy_envelope", lambda p: {"t": [], "db": [], "z": []})
    monkeypatch.setattr(hl.audio_mod, "window_stats", lambda env, s, e: {"mean_z": 0.0})
    res = hl.find_highlights("x.mp4", tr, num_clips=2, min_s=6, max_s=18, provider="openai", log=lambda *_: None)
    assert res["provider"] == "heuristic"
    assert "timed out" in res["error"]
    assert res["highlights"][0]["id"] == "h1"
