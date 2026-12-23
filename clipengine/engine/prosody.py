"""Audio prosody signals for clip finding.

Turns the RMS energy envelope plus word timing into compact tags that are
injected into the timestamped transcript sent to the LLM, so the clip finder
can *hear* where the hype is:

    [ENERGY SPIKE +12dB]  sentence peak far above the stream's typical speech level
    [LAUGH/SHOUT BURST]   >= 0.5 s of sustained very loud audio (laughing, yelling)
    [DRAMATIC PAUSE 1.2s] a silence before an energetic line (setup -> punchline)
    [RAPID CADENCE]       fast talking (>= ~4.2 words/s), usually excitement or a rant

Also gives measured sub-scores for the virality rubric (audio_energy 0-15 and
pacing_density 0-10).
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from . import playbook


def _db_array(env: Dict) -> np.ndarray:
    return np.asarray(env.get("db") or [], dtype=np.float32)


def speech_level(env: Dict) -> float:
    db = _db_array(env)
    voiced = db[db > -50]
    return float(np.median(voiced)) if voiced.size else -30.0


def window(env: Dict, start: float, end: float) -> np.ndarray:
    db = _db_array(env)
    hop = float(env.get("hop_s") or 0.1)
    if not db.size:
        return db
    a, b = max(0, int(start / hop)), max(int(start / hop) + 1, int(end / hop))
    return db[a:b]


def burst_seconds(env: Dict, start: float, end: float, z_thr: float) -> float:
    """Longest run of hops whose z-score is above z_thr (seconds)."""
    z = np.asarray(env.get("z") or [], dtype=np.float32)
    hop = float(env.get("hop_s") or 0.1)
    if not z.size:
        return 0.0
    a, b = max(0, int(start / hop)), max(int(start / hop) + 1, int(end / hop))
    seg = z[a:b] >= z_thr
    best = run = 0
    for v in seg:
        run = run + 1 if v else 0
        best = max(best, run)
    return best * hop


def sentence_tags(sentences: Sequence[Dict], env: Dict) -> List[List[str]]:
    cfg = playbook.section("prosody")
    spike_db = float(cfg.get("spike_db", 8.0))
    burst_z = float(cfg.get("burst_z", 1.8))
    burst_min = float(cfg.get("burst_min_s", 0.5))
    pause_s = float(cfg.get("pause_s", 1.0))
    rapid = float(cfg.get("rapid_wps", 4.2))
    base = speech_level(env)
    out: List[List[str]] = []
    prev_end = None
    for s in sentences:
        tags: List[str] = []
        seg = window(env, s["start"], s["end"])
        if seg.size:
            peak = float(np.percentile(seg, 95))
            if peak - base >= spike_db:
                tags.append(f"[ENERGY SPIKE +{int(round(peak - base))}dB]")
        if burst_seconds(env, s["start"], s["end"] + 0.6, burst_z) >= burst_min:
            tags.append("[LAUGH/SHOUT BURST]")
        if prev_end is not None:
            gap = s["start"] - prev_end
            if gap >= pause_s and seg.size and float(np.mean(seg)) >= base:
                tags.append(f"[DRAMATIC PAUSE {gap:.1f}s]")
        n = len(s.get("words") or []) or len(s.get("text", "").split())
        dur = max(0.3, s["end"] - s["start"])
        if n >= 5 and n / dur >= rapid:
            tags.append("[RAPID CADENCE]")
        out.append(tags)
        prev_end = s["end"]
    return out


def audio_energy_score(env: Dict, start: float, end: float) -> Dict:
    """0-15: measured vocal energy / spikes / dynamics of the window."""
    cfg = playbook.section("prosody")
    base = speech_level(env)
    seg = window(env, start, end)
    if not seg.size:
        return {"score": 6, "peak_over_speech_db": 0.0, "burst_s": 0.0, "dynamics_db": 0.0}
    voiced = seg[seg > -50]
    peak = float(np.percentile(seg, 97)) - base
    burst = burst_seconds(env, start, end, float(cfg.get("burst_z", 1.8)))
    dyn = float(np.percentile(voiced, 90) - np.percentile(voiced, 20)) if voiced.size > 10 else 0.0
    mean_rel = float(np.mean(voiced)) - base if voiced.size else -10.0
    s = 4.0
    s += min(5.0, max(0.0, peak - 2.0) * 0.55)          # spikes above normal speech
    s += min(3.0, burst * 2.0)                            # sustained laugh / shout
    s += min(2.0, max(0.0, dyn - 8.0) * 0.2)              # tension dynamics (quiet -> loud)
    s += min(1.0, max(0.0, mean_rel + 1.0) * 0.4)         # generally energetic delivery
    return {"score": int(round(max(0.0, min(15.0, s)))), "peak_over_speech_db": round(peak, 1),
            "burst_s": round(burst, 2), "dynamics_db": round(dyn, 1)}


def pacing_score(words: Sequence[Dict], start: float, end: float) -> Dict:
    """0-10: length in the sweet spot, words/s and dead air inside the window."""
    sel = playbook.section("selection")
    lo, hi = sel.get("sweet_spot_seconds", [18, 45])
    max_s = float(sel.get("max_seconds", 58))
    ws = [w for w in words if w["end"] > start and w["start"] < end]
    dur = max(0.1, end - start)
    gaps = [ws[i + 1]["start"] - ws[i]["end"] for i in range(len(ws) - 1)]
    dead = sum(g for g in gaps if g > 0.45)
    wps = len(ws) / dur
    s = 10.0
    if dur > max_s:
        s -= 6
    elif dur > hi:
        s -= min(3.0, (dur - hi) / 5.0)
    elif dur < lo:
        s -= min(3.0, (lo - dur) / 3.0)
    if wps < 1.6:
        s -= min(3.0, (1.6 - wps) * 3)
    s -= min(3.0, dead / dur * 12)  # dead air gets cut at render, but heavy gaps mean a slow moment
    return {"score": int(round(max(0.0, min(10.0, s)))), "duration": round(dur, 1), "words_per_s": round(wps, 2),
            "dead_air_s": round(dead, 2)}
