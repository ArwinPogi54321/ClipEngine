# Baseline QA: old engine (before the overhaul)

Audited by fresh, independent `clip-qa-supervisor` subagents (separate context, opus) on 2026-12-21. The QA packages were made with `scripts/prep_qa.py`.

## 03_Kevin_MCU_Cosign.mp4: **VERDICT: FAIL, SCORE 27**

`output/MEETING_THE_AVENGERS_ON_STREAM_beab38edf87e/03_Kevin_MCU_Cosign_qa/`

Rubric: opening_hook 8 · viral_pillar 7 · audio_energy 6 · narrative_payoff 2 · pacing_density 4 · visual_framing 0

Hard fails:
1. The caption is fixed at ~66.5–69.8% and lands on the streamer's face in **all 8 frames**: nose and cheeks in F1/F2/F4/F6, eyes and brow in F3/F7/F8, mouth and chin in F5.
2. Garbled captions are burned in: "FOR WILDS WITH" (a mangled donation shout-out), the stray "game.", and "Kevin" (Feige) never explained.
3. 0.68 s of dead air at 9.01–9.69 s.
4. The clip needs VOD context: who is Kevin, and what is the co-sign for?
5. There is no payoff. After 4.4 s it trails into donation thank-yous and ends on the truncated fragment "How I'm gonna ETA?".

The framing is a full-height 9:16 slice. The head sits at 44–87% of the frame, the mouth and chin fall under the 78% UI line, and the top half is empty background.

## 01_Funko_Pop_Flamed.mp4: **VERDICT: FAIL, SCORE 28**

`output/MEETING_THE_AVENGERS_ON_STREAM_beab38edf87e/01_Funko_Pop_Flamed_qa/`

Rubric: opening_hook 7 · viral_pillar 8 · audio_energy 7 · narrative_payoff 3 · pacing_density 3 · visual_framing 0

Hard fails:
1. The caption covers the face in 6 of 8 frames (mouth, beard, jaw, cheek).
2. The streamer is missing for ~14 s (frames 2–3). The clip shows only a static Google Images page, even though the source has a webcam PiP.
3. The slang is broken: Whisper's split "y" + "'all" renders as "ALL".
4. Nine silence gaps over 0.45 s remain, adding up to ~2.5 s in the first 6 s.
5. The opener needs context: "you look like a funko pop" answers something the viewer never sees.
6. There is no payoff. The clip drifts into a "17.2 million subs" tangent and spams "hold on".

The cross-check also found that `face_visible_pct` was inflated by YuNet false positives on Funko figure images.

## Root causes found
| Symptom | Root cause | Fix location |
|---|---|---|
| Captions on faces | A fixed `position_pct: 68` for every clip; nothing knows where the face is | `subtitles.py` / `layout.py`: face-aware, per-scene caption Y plus a math gate |
| Face in the bottom half or under the UI | The crop is always full source height, so it cannot move vertically | `layout.py`: zoom so the eye line lands at 28–38% |
| Streamer lost during screen-share | MediaPipe BlazeFace (128 px input) cannot see small facecam faces; no PiP mode | YuNet detector plus a PiP split-screen layout |
| "ALL" for "Y'ALL" | Whisper tokens are not normalised before captioning | `subtitles.normalize_tokens` |
| Dead air survived | Trim threshold 0.6 s with 0.12 s pads, word-timestamp based only | 0.3 s word gaps plus `silencedetect` on the loudnormed audio |
| Mid moments, score 90+ | A single-pass LLM self-score with no audio signal and no critic | Prosody tags, two-stage mining → critic, measured rubric, triage |
