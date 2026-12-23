"""Quality overhaul: framing / PiP, face-safe captions (zero overlap, safe zones),
token normalisation, prosody, virality scoring, triage and dedupe."""
import re

import numpy as np
import pytest

from clipengine.engine import captionbox as cb
from clipengine.engine import highlights as hl
from clipengine.engine import layout, prosody
from clipengine.engine.render import keep_segments, text_positions
from clipengine.engine.subtitles import Placement, build_ass, chunk_words, normalize_tokens

H, W = cb.H, cb.W


def _words(text, t0=0.0, step=0.35):
    out, t = [], t0
    for tok in text.split():
        out.append({"start": round(t, 3), "end": round(t + step - 0.05, 3), "word": tok, "prob": 0.95})
        t += step
    return out


# ------------------------------------------------------------------ framing / PiP

def test_legacy_layout_names_map_to_scene_modes():
    assert layout.normalize_layout("auto-speaker-crop") == "auto"
    assert layout.normalize_layout("split-screen") == "multi"
    assert layout.normalize_layout("blurred-bg-fit") == "screen"
    assert layout.normalize_layout("pip-split") == "pip"
    assert layout.normalize_layout("speaker-crop") == "speaker"


def _track(cx, cy, w, presence=0.9, motion=0.03, score=0.9):
    return {"cx": cx, "cy": cy, "w": w, "h": w * 1.8, "presence": presence, "motion": motion, "score": score,
            "sx": 0.005, "sy": 0.005}


def test_classifier_small_still_webcam_at_edge_is_pip():
    mode, extra = layout.classify_scene([_track(0.10, 0.47, 0.02)])
    assert mode == "pip" and extra["face"]["cx"] == pytest.approx(0.10)


def test_classifier_big_face_is_speaker_and_two_apart_is_multi():
    assert layout.classify_scene([_track(0.55, 0.6, 0.11)])[0] == "speaker"
    assert layout.classify_scene([_track(0.30, 0.5, 0.08), _track(0.72, 0.5, 0.08)])[0] == "multi"


def test_classifier_user_facecam_box_forces_pip():
    tinfo = [_track(0.10, 0.47, 0.02, motion=0.0)]
    mode, extra = layout.classify_scene(tinfo, facecam_box_norm=[0.0, 0.35, 0.18, 0.55])
    assert mode == "pip" and extra["box_method"] == "user"


def test_classifier_no_faces_is_screen():
    assert layout.classify_scene([])[0] == "screen"


def test_pip_geometry_puts_facecam_in_top_38pct_pane():
    g = layout._pip_geometry({"cx": 0.098, "cy": 0.47, "w": 0.019, "h": 0.034}, [0, 380, 352, 592], 1920, 1080)
    assert g["pane_h"] == pytest.approx(H * 0.38, abs=4)
    x, y, w, h = g["cam_crop"]
    assert w > 0 and h > 0 and abs(w / h - W / g["pane_h"]) < 0.05      # pane aspect, no stretching
    cx, cy = 0.098 * 1920, 0.47 * 1080
    assert x <= cx <= x + w and y <= cy <= y + h                          # the face is inside the pane crop


def _plan(mode, faces_out, extra=None):
    sc = {"index": 0, "t0": 0.0, "t1": 10.0, "mode": mode, "faces_out": faces_out}
    sc.update(extra or {})
    return {"duration": 10.0, "scenes": [sc]}


def test_speaker_captions_sit_below_the_chin_and_above_the_dead_zone():
    face = (380.0, 420.0, 700.0, 980.0)            # big talking head, chin at 51%
    plan = _plan("speaker", [(t / 2, [face]) for t in range(20)])
    scenes, faces = text_positions(plan, [(0.0, 10.0)], {"font_size": 80})
    cy = scenes[0]["caption_y"]
    assert cb.expand_face(face)[3] < cy - 40          # below the expanded chin
    assert cy + 60 < H * cb.DEAD_ZONE_Y               # box stays above the 78% line


def test_pip_captions_sit_on_the_seam_not_on_the_facecam():
    pane = int(H * 0.38)
    plan = _plan("pip", [(t / 2, [(420.0, 120.0, 660.0, 560.0)]) for t in range(20)],
                 {"pip": {"pane_h": pane, "content_crop": [0, 0, 1440, 1080], "content_top": pane + 60,
                          "cam_crop": [0, 380, 352, 256]}})
    scenes, _ = text_positions(plan, [(0.0, 10.0)], {"font_size": 80})
    cy = scenes[0]["caption_y"]
    assert pane < cy - 40 and cy < H * 0.5


# ------------------------------------------------------------------ captions: zero overlap + safe zones

def _check_report(report, faces):
    caps = [r for r in report if r["kind"] in ("caption", "hook") and r.get("box")]
    assert caps
    for r in caps:
        assert not cb.zone_violations(r["box"]), (r["text"], r["box"])
        assert r["box"][3] <= H * cb.DEAD_ZONE_Y and r["box"][1] >= H * cb.TOP_FORBIDDEN
        assert r["box"][2] <= W * cb.RIGHT_RAIL_X
        for f in faces:
            assert cb.iou(r["box"], cb.expand_face(f)) == 0, (r["text"], r["box"], f)
        if r["kind"] == "caption":
            assert 1 <= r["words"] <= 4


@pytest.mark.parametrize("face", [
    (330.0, 700.0, 750.0, 1350.0),    # low face: default caption band (68-74%) would hit the chin
    (300.0, 250.0, 780.0, 900.0),     # high face
    (250.0, 1000.0, 600.0, 1400.0),   # face right in the preferred band
])
def test_build_ass_never_puts_text_on_a_face(face):
    words = _words("this is the craziest thing that ever happened on stream bro no way chat")
    placement = Placement([{"out_start": 0.0, "out_end": 99.0, "caption_y": H * 0.70, "hook_y": H * 0.2}],
                          [(t / 2, [face]) for t in range(14)])
    report = []
    ass = build_ass(words, 6.0, {"font": "Arial Black", "font_size": 80, "position_pct": "auto"},
                    hook_text="Kai Got Flamed", placement=placement, report=report)
    assert "Dialogue:" in ass
    _check_report(report, [face])
    assert not any(r.get("face_overlap") for r in report if r["kind"] == "caption")


def test_caption_flash_crossing_a_scene_cut_is_placed_per_scene():
    words = _words("what a crazy moment right here")
    scenes = [{"out_start": 0.0, "out_end": 0.9, "caption_y": 1380.0, "hook_y": 300.0},
              {"out_start": 0.9, "out_end": 9.0, "caption_y": 816.0, "hook_y": 950.0}]
    face_a = (380.0, 600.0, 700.0, 1000.0)   # only in scene A
    face_b = (400.0, 1150.0, 700.0, 1500.0)  # only in scene B
    faces = [(0.2, [face_a]), (0.5, [face_a]), (0.8, [face_a]), (1.0, [face_b]), (1.5, [face_b]), (2.0, [face_b])]
    report = []
    build_ass(words, 3.0, {"font_size": 80}, placement=Placement(scenes, faces), report=report)
    caps = [r for r in report if r["kind"] == "caption"]
    crossing = [r for r in caps if r["start"] < 0.9 < r["end"]]
    assert not crossing                                  # split at the cut
    for r in caps:
        f = face_a if r["end"] <= 0.9 + 1e-6 else face_b
        assert cb.iou(r["box"], cb.expand_face(f)) == 0
        if r["start"] >= 0.9 - 1e-6:
            assert abs(r["y"] - 816.0) < 60                  # stays on the PiP seam


def test_tokens_are_normalised_and_terms_never_split():
    ws = _words("y 'all said 350 ,000 subs like a Funko Pop what")
    toks = [w["word"] for w in normalize_tokens(ws, {})]
    assert "y'all" in toks and "350,000" in toks
    chunks = [" ".join(w["word"] for w in c) for c in chunk_words(normalize_tokens(ws, {}), 3)]
    assert any("Funko Pop" in c for c in chunks)
    assert all(len(c.split()) <= 4 for c in chunks)


def test_corrections_fix_names():
    out = normalize_tokens(_words("shout out kai cenot"), {"kai cenot": "Kai Cenat"})
    assert " ".join(w["word"] for w in out).endswith("Kai Cenat")


def test_keep_segments_trims_dead_air_over_threshold():
    ws = _words("one two three", 0.0) + _words("four five", 3.0)
    segs = keep_segments(ws, 0.0, 4.0, max_silence=0.45, pad=0.08)
    assert len(segs) == 2 and segs[0][1] < 2.0 and segs[1][0] > 2.5


# ------------------------------------------------------------------ prosody + scoring + triage + dedupe

def _env(duration=60.0, spike_at=None):
    n = int(duration / 0.1)
    db = np.full(n, -24.0)
    if spike_at is not None:
        a = int(spike_at / 0.1)
        db[a:a + 12] = -8.0
    z = (db - db.mean()) / (db.std() or 1.0)
    return {"hop_s": 0.1, "db": db.round(2).tolist(), "z": z.round(3).tolist()}


def test_prosody_tags_energy_spike_and_burst():
    sents = [{"start": 0.0, "end": 3.0, "text": "calm intro here", "words": []},
             {"start": 10.0, "end": 12.0, "text": "NO WAY BRO", "words": []}]
    tags = prosody.sentence_tags(sents, _env(spike_at=10.2))
    assert not tags[0]
    assert any(t.startswith("[ENERGY SPIKE +") for t in tags[1])
    assert "[LAUGH/SHOUT BURST]" in tags[1]
    assert any(t.startswith("[DRAMATIC PAUSE") for t in tags[1])


def test_audio_energy_score_rewards_spikes():
    flat = prosody.audio_energy_score(_env(), 0, 30)["score"]
    hot = prosody.audio_energy_score(_env(spike_at=12), 0, 30)["score"]
    assert 0 <= flat < hot <= 15


@pytest.mark.parametrize("total,tier", [(100, "ready"), (80, "ready"), (79, "quick_fix"), (60, "quick_fix"),
                                        (59, "skip"), (0, "skip")])
def test_triage_thresholds(total, tier):
    assert hl.triage(total) == tier


def test_visual_framing_forced_to_zero_retriages():
    h = {"virality": {"opening_hook": 22, "viral_pillar": 22, "audio_energy": 12, "narrative_payoff": 13,
                      "pacing_density": 9, "visual_framing": 7}}
    h["virality"]["total"] = hl.rubric_total(h["virality"])
    assert h["virality"]["total"] == 85
    hl.apply_visual_framing(h, 0, "face covered by caption")
    assert h["score"] == 78 and h["tier"] == "quick_fix" and h["virality"]["visual_framing"] == 0


def test_refine_bounds_starts_on_a_sentence_and_respects_limits():
    words = []
    t = 0.0
    for sent in ["So anyway that happened.", "Nobody tells you this secret about streaming.",
                 "You have to be yourself every single day.", "That is literally it chat.", "And then we left."]:
        for tok in sent.split():
            words.append({"start": round(t, 2), "end": round(t + 0.4, 2), "word": tok})
            t += 0.5
        t += 0.4
    sents = hl.sentences_from_words(words)
    i0, i1, st, en = hl.refine_bounds(3.1, 12.0, sents, min_s=5, max_s=58)
    assert sents[i0]["text"].startswith("Nobody")                      # snapped to the sentence start
    assert st <= sents[i0]["start"] and st > sents[i0 - 1]["end"]      # no tail of the previous sentence
    assert en >= sents[i1]["end"] and en - st <= 58


def test_full_pipeline_scores_triage_and_dedupes(monkeypatch):
    words = []
    t = 0.0
    text = ("Nobody believed me when I said this. I swear I was not lying. Wait what is that? No way bro. "
            "Thank you so much for the 10 gifted subs. Appreciate it. "
            "Nobody believed me when I said this again. I swear I was not lying chat.")
    for tok in text.split():
        words.append({"start": round(t, 2), "end": round(t + 0.35, 2), "word": tok, "prob": 0.9})
        t += 0.45
        if tok.endswith((".", "?")):
            t += 0.7
    tr = {"duration": t + 1, "words": words, "segments": []}
    monkeypatch.setattr(hl.audio_mod, "energy_envelope", lambda p: _env(t + 1, spike_at=8.0))
    res = hl.find_highlights("x.mp4", tr, num_clips=2, min_s=6, max_s=20, target_s=10, provider="heuristic",
                             log=lambda *_: None)
    hs = res["highlights"]
    assert hs and res["provider"] == "heuristic"
    for h in hs:
        v = h["virality"]
        assert v["total"] == h["score"] == hl.rubric_total(v)
        assert h["tier"] == hl.triage(h["score"])
        assert 6 - 0.5 <= h["end_time"] - h["start_time"] <= 20.5
        assert set(h["justification"]) == set(hl.RUBRIC_MAX)
    ids = {h["id"] for h in hs}
    assert all(h["duplicate_of"] in ids for h in hs if h.get("duplicate_of"))
    assert sum(1 for h in hs if h["selected"]) <= 2
    donation = [h for h in hs if re.search(r"gifted|Appreciate", h["transcript"])]
    for h in donation:
        assert h["virality"]["viral_pillar"] <= 12 or any("donation" in f.lower() for f in h["fixes"])


def test_chunks_respect_sentences_fillers_and_zero_length_words():
    from clipengine.engine.subtitles import chunk_words, normalize_tokens

    def ws(spec):
        out, t = [], 0.0
        for tok in spec.split():
            out.append({"word": tok, "start": round(t, 2), "end": round(t + 0.2, 2)})
            t += 0.25
        return out

    flashes = [" ".join(w["word"] for w in c) for c in chunk_words(ws("give you this. OK. You may notice my hat here. Yes."), 3)]
    assert "OK." in flashes and "Yes." in flashes             # a sentence never shares a flash with the next one
    assert not any(f.endswith(("this", "here")) for f in flashes)
    flashes = [" ".join(w["word"] for w in c) for c in chunk_words(ws("why bro like why would y'all do that"), 3)]
    assert not any(f.split()[-1] == "like" for f in flashes[:-1])  # no dangling filler at a flash end
    z = normalize_tokens([{"word": "possible.", "start": 1.0, "end": 1.3}, {"word": "I", "start": 2.5, "end": 2.5},
                          {"word": "think", "start": 2.5, "end": 2.5}, {"word": "it's", "start": 2.6, "end": 2.8}])
    assert all(w["end"] - w["start"] >= 0.04 for w in z)       # zero-length words get real time
    assert z[1]["start"] >= 1.3 and z[2]["end"] <= 2.6 + 1e-6


def test_body_false_positive_faces_are_dropped_but_real_faces_kept():
    from clipengine.engine import captionbox as cb
    # armour emblem on the shoulder of a speaker close-up
    assert cb.drop_body_false_positives([(446, 670, 796, 1169), (717, 1135, 941, 1505)]) == [(446, 670, 796, 1169)]
    # PiP: webcam face in the pane, a person in the screen content far below -> both real
    assert len(cb.drop_body_false_positives([(352, 264, 459, 407), (338, 1006, 460, 1172)])) == 2
    # close-up on top, small two-shot faces further down -> all real
    assert len(cb.drop_body_false_positives([(300, 150, 560, 560), (330, 1070, 420, 1180), (600, 1130, 680, 1230)])) == 3


# ------------------------------------------------------------------ iteration 2: reactions, phrases, groups

def test_loud_reaction_in_a_word_gap_is_kept_but_quiet_gap_is_cut():
    ws = _words("we love you", 0.0, 0.3) + _words("oh my gosh", 4.0, 0.3)
    quiet = keep_segments(ws, 0.0, 5.0, 0.3, 0.08)
    assert not any(a < 2.0 < b for a, b in quiet)                   # 0.9-4.0 s word gap is dead air
    loud = keep_segments(ws, 0.0, 5.0, 0.3, 0.08, loud=[(1.5, 2.6)])  # ...unless someone is screaming in it
    assert any(a <= 1.5 and 2.6 <= b for a, b in loud)


def test_mistimed_word_inside_measured_silence_is_not_protected_and_still_captioned():
    from clipengine.engine.subtitles import remap_words
    ws = [{"start": 0.0, "end": 0.5, "word": "biggest"}, {"start": 0.5, "end": 0.8, "word": "thing"},
          {"start": 1.0, "end": 1.1, "word": "on"}, {"start": 1.15, "end": 1.25, "word": "the"},
          {"start": 1.3, "end": 1.4, "word": "internet."}, {"start": 1.6, "end": 1.9, "word": "Oh"}]
    segs = keep_segments(ws, 0.0, 2.0, 0.6, 0.05, extra_cuts=[(0.85, 1.5)])
    assert not any(a < 1.2 < b for a, b in segs)                     # the silence is cut despite the ASR words
    out = remap_words(ws, 0.0, segs, pin_ranges=[(0.85, 1.5)])
    assert [w["word"] for w in remap_words(ws, 0.0, segs)] == ["biggest", "thing", "Oh"]  # edited-out words stay out
    assert [w["word"] for w in out] == ["biggest", "thing", "on", "the", "internet.", "Oh"]
    assert all(b["start"] >= a["start"] for a, b in zip(out, out[1:]))
    assert all(w["end"] > w["start"] for w in out)


def test_phrase_aware_chunks_keep_phrases_together():
    text = lambda chs: [" ".join(w["word"] for w in c) for c in chs]
    got = text(chunk_words(normalize_tokens(_words("We love you brother.")), 4, 16, 0.6))
    assert got == ["We love you brother."]
    got = text(chunk_words(normalize_tokens(_words("watching right now and he's the biggest thing")), 4, 16, 0.6))
    assert not any(c.endswith("right") for c in got) and not any(c.startswith("now") for c in got)
    got = text(chunk_words(normalize_tokens(_words("we love you You love me?")), 4, 16, 0.6))
    assert "You love me?" in got
    got = text(chunk_words(normalize_tokens(_words("Yo, he's the biggest thing")), 4, 16, 0.6))
    assert got[0] != "Yo,"


def test_group_crop_keeps_the_biggest_face_and_fills_half_the_frame():
    from clipengine.engine.framing import Face

    class S:
        def __init__(self, t, faces):
            self.t, self.faces = t, faces

    class T:
        def __init__(self, hits):
            self.hits = hits
    sw, sh = 1920, 1080
    samples = [S(i * 0.2, []) for i in range(20)]
    a = {i: Face(0.30, 0.3, 0.045, 0.1, 0.9) for i in range(20)}
    b = {i: Face(0.45, 0.3, 0.045, 0.1, 0.9) for i in range(20)}
    star = {i: Face(0.80, 0.3, 0.07, 0.15, 0.9) for i in range(20)}
    g = layout._group_path(samples, list(range(20)), [{"track": T(a)}, {"track": T(b)}, {"track": T(star)}],
                           0.0, 4.0, sw, sh, 30.0)
    assert g["pic_h"] >= 0.5 * H - 2
    x0 = g["x"][len(g["x"]) // 2]
    assert x0 <= (0.80 - 0.07 * 1.4) * sw + 2 and x0 + g["crop_w"] >= (0.80 + 0.07 * 1.4) * sw - 2
    assert g["pic_top"] >= 0.12 * H


def test_side_overlay_found_on_moving_background_and_absent_without_one():
    rng = np.random.default_rng(0)
    base = (rng.random((540, 1400, 3)) * 255).astype(np.uint8)
    import cv2
    base = cv2.GaussianBlur(base, (0, 0), 9)                                     # soft scenery, like footage
    frames, plain = [], []
    for k in range(20):
        bg = np.ascontiguousarray(base[:, k * 20:k * 20 + 960])                 # the camera pans
        plain.append(bg.copy())
        img = bg.copy()
        img[20:300, 800:950] = 30
        for r in range(30, 290, 12):                                             # chat lines
            img[r:r + 5, 810:810 + int(rng.integers(60, 135))] = 240
        frames.append(img)
    ov = layout.find_side_overlay(frames)
    assert ov is not None and 0.75 <= ov[0] <= 0.86 and ov[1] == 1.0
    assert layout.find_side_overlay(plain) is None


def test_follow_cam_opens_to_two_shot_and_never_half_cuts_a_face():
    cwn = 0.316
    c = layout._frame_target(0.65, 0.057, [(0.47, 0.047), (0.35, 0.046)], cwn)
    l, r = c - cwn / 2, c + cwn / 2
    assert l <= 0.65 - 0.057 and r >= 0.65 + 0.057          # streamer in
    assert l <= 0.47 - 0.03 and r >= 0.47 + 0.03            # the person he talks to, in
    for ox, ow in [(0.47, 0.047), (0.35, 0.046)]:            # nobody half in / half out
        f0, f1 = ox - 0.6 * ow, ox + 0.6 * ow
        assert f1 <= l + 1e-9 or f0 >= r - 1e-9 or (f0 >= l - 1e-9 and f1 <= r + 1e-9)
    alone = layout._frame_target(0.5, 0.06, [(0.05, 0.05)], cwn)   # nobody within reach: streamer centred
    assert abs(alone - 0.5) < 1e-6


def test_comma_is_a_natural_flash_break():
    got = [" ".join(w["word"] for w in c) for c in chunk_words(normalize_tokens(_words("Yo, oh my gosh,")), 3, 16, 0.6)]
    assert got == ["Yo,", "oh my gosh,"] or got == ["Yo, oh my gosh,"]


def _seat_samples(stand_at, dur=14.0, fps=5):
    F = layout.Face
    out = []
    for i in range(int(dur * fps)):
        t = i / fps
        kai = F(0.3, 0.4, 0.06, 0.1, 0.9) if t < stand_at else F(0.45, 0.25, 0.06, 0.1, 0.9)
        out.append(layout.Sample(t=t, faces=[kai, F(0.7, 0.42, 0.06, 0.1, 0.9)], hist=np.zeros(1)))
    return out


def test_seated_two_shot_splits_where_someone_stands_up():
    tb = layout._standup_break(_seat_samples(10.0), 0.0, 14.0)
    assert tb is not None and 9.3 <= tb <= 10.1
    assert layout._standup_break(_seat_samples(99.0), 0.0, 14.0) is None      # nobody gets up
    assert layout._standup_break(_seat_samples(3.0), 0.0, 14.0) is None       # never sat for long


def test_editor_cut_drops_a_word_mostly_inside_it():
    from clipengine.engine.subtitles import remap_words
    ws = [{"word": "bro.", "start": 0.2, "end": 0.5}, {"word": "like", "start": 1.0, "end": 1.3},
          {"word": "can", "start": 1.3, "end": 1.6}]
    out = remap_words(ws, 0.0, [(0.0, 0.6), (1.25, 2.0)], hard_cuts=[(0.6, 1.25)])
    assert [w["word"] for w in out] == ["bro.", "can"]


def test_short_flash_stays_up_longer_instead_of_appearing_early():
    from clipengine.engine.subtitles import min_flash_times
    ch = [[{"word": "so", "start": 0.0, "end": 0.9}], [{"word": "what?", "start": 1.0, "end": 1.2}],
          [{"word": "funko", "start": 1.2, "end": 2.6}]]
    out = min_flash_times(ch, 0.45, 3.0)
    assert out[1][0]["start"] >= 1.0 - 0.151                      # never more than 0.15 s ahead of the voice
    assert out[2][0]["start"] - out[1][0]["start"] >= 0.44


def test_clip_end_runs_on_into_the_streamers_reaction():
    sents = [{"text": "This was the last one that existed.", "start": 0.0, "end": 2.0},
             {"text": "Can you sign this for me?", "start": 2.4, "end": 3.2},
             {"text": "Oh my god.", "start": 3.5, "end": 4.0},
             {"text": "Thank you so much.", "start": 4.6, "end": 5.2},
             {"text": "So anyway the next thing on the schedule is a long talk.", "start": 5.6, "end": 9.0}]
    j, end = hl.reaction_tail(0, 1, 0.0, 3.45, sents, None, 58)
    assert j == 3 and 5.2 <= end <= 5.45                   # "Oh my god." + "Thank you so much." kept
    j2, end2 = hl.reaction_tail(0, 3, 0.0, 5.45, sents, None, 58)
    assert j2 == 3                                         # the ramble after is not a reaction


def test_frame_sampler_labels_do_not_drift(tmp_path):
    import subprocess
    from clipengine.ffmpeg_utils import ffmpeg
    vid = tmp_path / "count.mkv"   # frame n has brightness 2n: the label must match the content
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=30:d=4",
                    "-vf", "format=gray,geq=lum='2*N'", "-c:v", "ffv1", str(vid)], check=True)
    seen = [(t, float(im.mean())) for t, im in layout.iter_frames(str(vid), 0.0, 4.0, 4.0, 64)]
    assert len(seen) >= 15
    for t, lum in seen:
        assert abs(lum / 2 - round(t * 30)) <= 1.0, (t, lum / 2)


def test_collapsed_or_missing_words_over_speech_are_flagged_for_re_asr():
    from clipengine.engine.transcriber import suspicious_spans
    rms = np.full(400, -20.0)              # 12 s of steady speech-level audio at 30 ms hops
    rms[300:] = -70.0                      # then silence
    words = [{"word": "yo", "start": 100.0, "end": 100.4}, {"word": "he's", "start": 100.4, "end": 100.8},
             {"word": "my", "start": 101.0, "end": 103.6},          # one word stretched over a phrase
             {"word": "wow", "start": 106.0, "end": 106.4}]         # 2.4 s gap while someone talks
    spans = suspicious_spans(words, rms, 0.03, 100.0, 12.0)
    assert any(a <= 1.1 and b >= 3.5 for a, b in spans)
    assert any(a <= 3.7 and b >= 5.9 for a, b in spans)
    assert not any(a >= 9.5 for a, b in spans)                     # quiet tail: nothing to re-hear


def test_follow_cam_keeps_the_streamer_out_of_the_button_rail():
    cwn = 0.316
    for scx in (0.2, 0.5, 0.8):
        c = layout._edge_fix(scx, scx, 0.05, [], cwn, scx - 0.53 * cwn + cwn / 2 - cwn / 2, scx + 0.28 * cwn)
        assert c - cwn / 2 <= scx <= c + cwn / 2


def test_hashtags_prefer_names_and_skip_fillers():
    from clipengine.engine.metadata import topic_hashtags
    tags = topic_hashtags("Yeah, it's possible. Oh my gosh, Shuri said Wakanda loves you. Yeah yeah.",
                          hook="Kai Meets Shuri And Loses It")
    assert tags[:2] == ["#shuri", "#wakanda"]
    assert not {"#yeah", "#possible", "#meets", "#god", "#gosh", "#loves", "#kai"} & set(tags)
    # two hook words the clip says together make one tag, and no leftover half of it
    tags = topic_hashtags("You look like a Funko Pop, bro. A Funko Pop? Are we serious?", hook="Chat Called Kai A Funko Pop")
    assert tags[0] == "#funkopop" and "#funko" not in tags and "#pop" not in tags


def test_a_face_inside_both_split_crops_is_avoided_in_both_panes():
    # follow split: the streamer walks into the shot of the people on top -> on screen twice
    from clipengine.engine.layout import map_face_to_outputs
    from clipengine.engine.framing import Face
    sc = {"mode": "multi", "multi": {"pane_h": 960, "crops": [[400, 0, 800, 711], [500, 100, 600, 533]],
                                      "dyn": {"x": [500, 520], "y": [100, 100], "fps": 30}}}
    f = Face(cx=0.42, cy=0.25, w=0.05, h=0.09, score=0.9)
    boxes = map_face_to_outputs(sc, f, 1920, 1080, 1)
    assert len(boxes) == 2
    assert boxes[0][3] <= 960 and boxes[1][1] >= 960


@pytest.mark.parametrize("face_frac", [0.12, 0.25, 0.41, 0.6, 0.9])
def test_speaker_crop_never_exceeds_the_source(face_frac):
    # a tight close-up (face 41% of a 1080p frame) once asked ffmpeg for an 832x1478 crop
    sp = {"target_face_center_pct": 36, "target_face_height_pct": 20, "max_face_height_pct": 30,
          "max_bottom_extension_pct": 21}
    sw, sh = 1920, 1080
    cw, ch = layout._speaker_crop_size(face_frac * sh, 0.5 * sh, sw, sh, 2.0, sp)
    assert 0 < cw <= sw and 0 < ch <= 1.26 * sh
    assert cw % 2 == 0 and ch % 2 == 0
    assert abs(cw / ch - 9 / 16) < 0.01
    if face_frac <= 0.3:
        assert ch <= sh          # only a close-up past the face cap frames taller than the source
    else:                        # past the cap: wider (blurred strip below), the face shrinks toward 30%
        assert ch >= sh and face_frac * sh / ch <= max(0.3, face_frac / 1.26) + 0.01



def test_neckline_under_a_close_up_face_is_not_a_second_face():
    face = (330, 420, 720, 920)            # a close-up face
    chest = (40, 730, 620, 1420)           # a wider "face" box on the neckline, overlapping the chin
    side = (760, 450, 1040, 800)           # a real neighbour beside her
    kept = cb.drop_body_false_positives([face, chest, side])
    assert face in kept and side in kept and chest not in kept
    # two people stacked in a split (top pane, bottom pane) are both kept
    top, bottom = (380, 300, 700, 700), (380, 1050, 700, 1450)
    assert len(cb.drop_body_false_positives([top, bottom])) == 2


def test_same_palette_cut_is_found_by_the_thumbnail():
    # two shots of one orange set: the histogram barely moves, the picture's layout does
    rng = np.random.default_rng(0)
    hist = np.ones(576, np.float32) / 576
    a = rng.uniform(80, 120, (18, 32)).astype(np.float32)
    b = a.copy()
    b[:, :16] += 60                                    # the close-up's face gone, a wide table in
    samples = [layout.Sample(t / 5, [], hist, [], (a if t < 25 else b) + rng.normal(0, 1, (18, 32)).astype(np.float32))
               for t in range(50)]
    hist2 = hist.copy()
    hist2[:150] *= 6                                 # Bhattacharyya ~0.30: under the 0.42 cut line
    hist2 /= hist2.sum()
    for s in samples[25:]:
        s.hist = hist2
    cuts = layout.detect_scenes(samples, 10.0)
    assert len(cuts) == 2 and abs(cuts[0][1] - 4.9) < 0.15


def test_lower_pane_hair_never_blocks_the_caption_above_the_seam():
    from clipengine.engine import captionbox as cb
    face = (400.0, 1000.0, 600.0, 1240.0)                       # expanded: 67 px of "hair" above it
    assert cb.expand_face(face)[1] < 960
    e = cb.expand_in_pane(face, 960)
    assert e[1] == 960 and e[3] == cb.expand_face(face)[3]
    top = (400.0, 300.0, 600.0, 540.0)
    assert cb.expand_in_pane(top, 960) == cb.expand_face(top)    # the upper pane is left alone


def test_split_captions_sit_above_the_seam_not_across_it():
    from clipengine.engine.render import text_positions
    from clipengine.engine.subtitles import Placement, build_ass
    plan = {"duration": 4.0, "scenes": [{"index": 0, "t0": 0.0, "t1": 4.0, "mode": "multi", "multi": {"pane_h": 960},
                                         "faces_out": [(t / 5, [(430, 250, 650, 560), (430, 1100, 650, 1380)]) for t in range(20)]}]}
    scenes, faces = text_positions(plan, [(0.0, 4.0)], {})
    rep = []
    build_ass([{"word": w, "start": i * 0.5, "end": i * 0.5 + 0.45} for i, w in enumerate("one two three four five six".split())],
              4.0, {}, placement=Placement(scenes, faces), report=rep)
    caps = [r for r in rep if r["kind"] == "caption"]
    assert caps and all(r["box"][3] <= 960 and not r["face_overlap"] for r in caps)


def test_hook_banner_holds_one_place_over_quick_cuts():
    from clipengine.engine.subtitles import Placement, build_ass
    # speaker / split / speaker: captions placed first take the one band the banner could keep
    scenes = [{"out_start": 0.0, "out_end": 1.1, "caption_y": 1420.0, "hook_y": 1300.0, "mode": "speaker"},
              {"out_start": 1.1, "out_end": 2.4, "caption_y": 890.0, "hook_y": 1000.0, "mode": "multi"},
              {"out_start": 2.4, "out_end": 6.0, "caption_y": 1420.0, "hook_y": 1300.0, "mode": "speaker"}]
    faces = [(t / 5, [(300, 380, 780, 1080)] if not 1.1 <= t / 5 < 2.4 else [(440, 260, 640, 540), (440, 1050, 640, 1310)])
             for t in range(30)]
    words = [{"word": w, "start": i * 0.4, "end": i * 0.4 + 0.38} for i, w in enumerate("a big plain test of the banner over cuts here".split())]
    rep = []
    build_ass(words, 6.0, {}, hook_text="Chocolate bar binge", placement=Placement(scenes, faces), report=rep)
    hooks = [r for r in rep if r["kind"] == "hook"]
    assert len(hooks) == 1 and not hooks[0].get("skipped") and hooks[0]["end"] == pytest.approx(3.0)
    hb = hooks[0]["box"]
    for c in (r for r in rep if r["kind"] == "caption"):
        assert not c["face_overlap"]
        if c["start"] < 3.0:
            assert c["box"][3] <= hb[1] or c["box"][1] >= hb[3]


def test_a_caption_never_blinks_on_the_short_side_of_a_cut():
    from clipengine.engine.subtitles import Placement, build_ass
    scenes = [{"out_start": 0.0, "out_end": 1.5, "caption_y": 1400.0, "hook_y": 300.0, "mode": "speaker"},
              {"out_start": 1.5, "out_end": 4.0, "caption_y": 890.0, "hook_y": 1000.0, "mode": "multi"}]
    faces = [(t / 5, [(300, 600, 780, 1100)] if t / 5 < 1.5 else [(200, 1050, 880, 1450)]) for t in range(20)]
    words = [{"word": w, "start": s, "end": s + 0.4} for w, s in (("one", 0.0), ("two.", 0.5), ("three", 1.45), ("four", 1.95))]
    rep = []
    build_ass(words, 4.0, {}, placement=Placement(scenes, faces), report=rep)
    assert all(r["end"] - r["start"] >= 0.2 for r in rep if r["kind"] == "caption")


def test_caption_with_no_free_band_covers_the_least_face():
    from clipengine.engine.subtitles import Placement, build_ass
    # rows of faces 220 px apart, closer than a caption fits, with one 90 px gap around y 660 (after the
    # padding): the caption goes there, not on a face at its default spot
    wall = [(x, y, x + 200, y + 180) for x in (150, 400, 650) for y in (0, 220, 406, 755, 975, 1195, 1415, 1635)]
    rep = []
    build_ass([{"word": "Oh", "start": 0.1, "end": 0.4}, {"word": "gosh", "start": 0.4, "end": 0.9}], 1.5, {},
              placement=Placement([{"out_start": 0, "out_end": 9, "caption_y": 1200.0, "hook_y": 300.0}], [(t / 5, wall) for t in range(8)]),
              report=rep)
    caps = [r for r in rep if r["kind"] == "caption"]
    assert caps and all(abs(r["y"] - 660) < 40 for r in caps)


def test_a_pushed_split_caption_skips_the_seam():
    from clipengine.engine.subtitles import _free_y
    face = [(100.0, 860.0, 900.0, 900.0)]                       # blocks the spot just above the seam
    assert abs(_free_y(100, face, 892, 240, 1490) - 960) < 54    # nearest free band lies on the seam ...
    y = _free_y(100, face, 892, 240, 1490, seam=960)
    assert abs(y - 960) >= 54 and abs(y - 892) < 180             # ... so take the next one beside it


def test_a_jacket_read_as_a_face_for_one_sample_is_dropped():
    from clipengine.engine import captionbox as cb
    face, jacket, front = (483, 203, 638, 427), (258, 499, 534, 894), (258, 499, 534, 894)
    tl = [(13.5, [face]), (13.75, [face, jacket]), (14.0, [face])]
    assert [len(b) for _, b in cb.drop_flicker_torsos(tl)] == [1, 1, 1]
    # the same box in every sample is a real person sitting in front: kept
    assert [len(b) for _, b in cb.drop_flicker_torsos([(t, [face, front]) for t in (13.5, 13.75, 14.0)])] == [2, 2, 2]
    # a one-sample face that is not a big box under another face (a quick head turn): kept
    other = (100, 1200, 250, 1400)
    assert [len(b) for _, b in cb.drop_flicker_torsos([(1.0, [face]), (1.25, [face, other]), (1.5, [face])])] == [1, 2, 1]


def test_a_blink_of_a_caption_joins_the_next_one():
    from clipengine.engine.subtitles import join_blinks
    w = lambda x, a, b: {"word": x, "start": a, "end": b}
    out = join_blinks([[w("No", 1.0, 1.3), w("way.", 1.3, 1.5)], [w("No,", 1.5, 1.6)], [w("you", 1.63, 1.7), w("didn't.", 1.7, 2.0)]])
    assert [[x["word"] for x in c] for c in out] == [["No", "way."], ["No,", "you", "didn't."]]


def test_lower_pane_keeps_headroom_and_leaves_the_other_shoulder_out():
    # the "Bad Taste" two-shot: a woman at the left, a man in the middle, framed bottom of the split
    woman = {"cx": 0.25, "cy": 0.44, "w": 0.086, "h": 0.188}
    man = {"cx": 0.53, "cy": 0.43, "w": 0.109, "h": 0.246}
    sw, sh = 1920, 1080
    geo = layout._separate_panes(layout._multi_geometry([woman, man], sw, sh), [woman, man], sw, sh)
    x, y, cw, ch = geo["crops"][1]
    hair = (man["cy"] - 0.78 * man["h"]) * sh
    assert (hair - y) / ch >= 0.02
    assert x >= (woman["cx"] + 1.1 * woman["w"]) * sw
    assert 0.3 <= (man["cx"] * sw - x) / cw <= 0.7
    assert x + cw <= sw and y + ch <= sh
