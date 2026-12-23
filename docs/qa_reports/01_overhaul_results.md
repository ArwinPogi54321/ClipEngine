# Quality overhaul: QA audit history (Avengers VOD, project beab38edf87e)

Every score below comes from a fresh, independent `clip-qa-supervisor` audit of the `_qa` folder made by `scripts/prep_qa.py`.

**Pass bar:** score ≥ 75 and zero hard fails.

## Before (old engine)

| Clip | Verdict | Score | Hard fails |
|---|---|---|---|
| 03_Kevin (old) | FAIL | 27 | face cropped, captions on faces, dead air |
| Funko (old) | FAIL | 28 | captions on faces, mid-sentence start |

## After: latest renders in `output/Kai_Avengers_QA/`

| Clip | Layout | Length | Guard + prep_qa | Last audits (newest last) |
|---|---|---|---|---|
| 01_Kevin_Last_Hat | seated two-shot split, then follow split (Kai followed) | 35.2 s | PASS: no overlap, no zone violation, 96% face | 68, 69, 67, 69, 63, 66, 60, 72, 62 (no hard fails since R4) |
| 02_Funko_Pop_Roast_PiP | speaker, then PiP split, then speaker | 12.6 s | PASS: no overlap, no zone violation, 100% face | 56, 57, 62, 55 (hard fail: empty cam pane, now fixed), 59 |
| 05_Real_Doctor_Doom_Walks_In (stronger moment) | split, then two-shot for the greeting and crouch, then follow | 22.8 s | PASS: no overlap, no zone violation, 100% face | 60, 55, 61, 66 (hard fail: invented captions), 64 (hard fail: Kai lost in the crouch), 59 (hard fail: the two-shot drops Kai in the crouch; the walk-in is a blur). Not passing: recommend a cleaner moment |
| 06_RDJ_Touches_Kais_Setup (stronger moment) | one full-height two-shot, freeze + cut to black end beat | 17.4 s | PASS: no overlap, no zone violation, 97% face | 60, 50, 70, 67, 65, 60, 72, **75 PASS (zero hard fails)** |
| 07_Avengers_Dont_Have_Internet (cleaner moment) | one split: two cast members on top, Kai + cast member below | 28.4 s | PASS: no overlap, no zone violation, 100% face | 60 (hard fail: opening crop), 49 (hard fail: 1-frame sliver flash, now fixed in the engine), 50 (visually clean; fails on content: a calm explanation with a mild payoff) |
| 08_Mackie_Sees_His_Memes (last moment) | split, then a Kai + Mackie two-shot | 26.5 s | FAIL in the guard: captions touch faces in a room of 20+ people; the two-shot shows the chat column | not audited (a certain hard fail) |
| 03_Shuri_Loves_Kai | follow split: Shuri and company on top, Kai followed below | 17.0 s | PASS: no overlap, no zone violation, 100% face | 53, 58, 55, 64, 68, 63 (hard fail: misheard words), 74 (hard fail: BRUH/BRO), 73, 73, 62 (no hard fails since R8) |

**Not yet at the pass bar (score ≥ 75, zero hard fails).**
- **Auditor variance is about ±10 points.** The same Shuri render logic scored 73, 73 and then 62. In R10 the only change was the chat-blur edge.
- **What the auditors keep naming:**
  - the two-pane split shows the same people twice;
  - Kai is unrecognisable for about 3 s while he runs off (source action);
  - for Kevin, a calm and low-energy moment.
- The hard fails found in rounds 1–6 were fixed in the engine. Each later round removed the previous round's hard fails.
- The scores are capped by two things:
  - **Content:** Funko is a mild chat roast, and Kevin is a calm monologue that ends in a gift.
  - **The source:** a single wide IRL camera, a 216×144 stream webcam, and shouted lines over crowd noise.

## Engine fixes made during the QA loop

**Captions**
- Overlap-based word remap.
- Word-core protection in silence trimming; slivers dropped or bridged.
- Zero-duration ASR words get real time.
- Chunking:
  - sentence-aware;
  - never ends a flash on a dangling filler;
  - breaks at pauses that dead-air trimming closed;
  - merges lone words.
- Correction tokens are split; term pairs are glued.

**Hook**
- Placed per scene.
- Sliver scenes borrow faces only from same-layout neighbours.
- Face samples at a scene's end boundary belong to the next scene.

**PiP**
- Face-tight webcam crop; whole-overlay fit only above the upscale cap.
- 16:9 content pane, which drops tab bars and taskbars.
- Content faces clipped at the screen's top edge.
- Zoom splits (close-up cut from the same wide shot):
  - frame the people;
  - drop the burned-in chat;
  - add headroom;
  - are used only when that person stays put (≥ 75% presence).

**Timeline**
- Frame-exact segment select, so layout switches line up with the caption timeline.
- Time-exact frame sampling. The old `fps=2` filter could label a frame from 0.25 s later.

**Boundaries**
- The clip never ends on the first word of a new sentence.
- Editor `cuts` and `holds` in the render spec.

**Detection**
- Small "faces" on a larger face's torso (armour emblems) are dropped.
- `prep_qa` pixel bands count only captions actually on screen. Screen-shared UI text no longer counts.

**Robustness**
- The bottom-pad blur radius is clamped. A thin pad strip had crashed ffmpeg.

## Engine fixes, rounds 10+ (the two RDJ clips, "pick stronger moments")

All of these live in the engine, so renders from the UI get them too. Per-clip choices (cuts, scene overrides, corrections, `end_beat`, `rehear`) are spec fields on the clip.

- **Captions only show words someone said.** A second listening pass over crowd noise was inventing lines ("WHAT'S UP? WHAT'S UP?", "WAIT WAIT WAIT", "AAAA…"). New rules check it against the clip's transcript:
  - runs with nothing in the transcript there are dropped;
  - a word repeated 3+ times over different transcript words is a decoder loop, so the transcript wins;
  - weak guesses (p < 0.6) the transcript never heard are swapped back for the transcript's words;
  - skipped transcript words inside a caught line go back in;
  - a lone short word over noise is dropped, and anything under p = 0.1 is dropped;
  - held screams spelled out ("A-A-A…") are never words, in captions or in the repair pass.
- **The second listening pass is deterministic** (temperature 0). It used to give different words on every render.
- **A per-clip `rehear: false` switch** captions from the transcript only, for moments that are mostly crowd noise.
- **Caption timing and grouping:**
  - flashes lead the voice by 0.1 s;
  - no one-frame blink at a sliver scene;
  - a repeated phrase keeps a caption across both takes;
  - single answers ("YES", "NO") and countdown digits stay on their own flash;
  - "like like" style stammers collapse.
- **Title bar:** a bar that runs the whole clip no longer fades out during the punchline.
- **End beat:** `end_beat: "black"` gives a 0.25 s freeze, then 0.4 s of black with no sound (for "the stream died").
- **Two-shot framing:**
  - the full source height, so the panel is about 60% of the screen instead of 47%;
  - the pair is picked from the main people, not someone across the room;
  - clamped clear of the burned-in chat;
  - centred, with faces kept left of 82% of the width;
  - the same frame across cuts when the new frame sits inside the old one.
- **Follow-cam split:** the streamer is either whole in the top pane or out of it (never sliced at the edge). The chat overlay is also found when it only sits in the top band of the frame.
- **Hashtags:** names from the title first, for example `#rdj #kai`.

### Round 12 (cleaner moment) engine fixes
- A scene the cuts leave under 0.4 s takes its neighbour's layout (no 1-frame crop flash under captions).
- Whisper's stock lines ("We'll be back", "Thanks for watching") and "-I -I -I" stutter marks are dropped, and glued repeats ("NONONO…") are split into words.
- Sentence punctuation is copied over from the transcript, so flashes split at speaker turns.
- In the follow split, the streamer's face centre stays within 66% of the pane width (clear of the button rail).
- Two-shot continuity (round 13): after a two-shot, the next scene keeps the same pair. If their faces are not found (heads down over the prints), the frame holds instead of jumping to a bigger seated pair.
- Lesson: the VOD transcript can miss whole lines (here "I am old and totally out of it…"). Before cutting a "pause", re-transcribe it.

## Engine fixes, rounds 7–9

**Captions**
- **Re-listen model.** The re-listen uses the medium model. Voiced stretches with no words are re-heard on their own.
- **Spelling.** "bruh" and "bro" render as one spelling.
- **Splitting.**
  - A vocative ("YOU BRO") stays with its sentence.
  - A vocative followed by a capital starts a new flash.
  - A breath is a preferred break.

**Hook banner**
- A long hook wraps to two balanced lines instead of shrinking to 40 px.
- The rendered box (side bearings and border) stays out of the right rail.

**Faces**
- A box much wider than tall is dropped. That was a hat in Kai's lap, which made captions jump.

**Follow split (lower pane)**
- **Motion.** The path is smoothed, with a dead zone.
- **Headroom.** The pane top stays above his hairline when he leans in.
- **Duplicates.** It leans away from the people already shown in the top pane.

**Chat overlay**
- Only the chat's own rows and counters are blurred, not a full-height column.
- The blur has soft edges, and the fade falls outside the chat.
- A corner "badge" that touches the chat column is ignored, because it is the chat.

**Metadata**
- The creator tag leads.
- Plural duplicates are dropped (#movie and #movies).
- Generic verbs are dropped (#earned, #notice).

## Engine fixes, rounds 3–6 (all in the engine, so the UI renders the same way)

**Layout**
- **Follow split.** When the people with the streamer can't fit in the 9:16 follow crop, the clip is stacked:
  - top pane: those people, held steady;
  - bottom pane: the streamer, followed.
  - Pane details:
    - the streamer keeps the pane he had in the previous split (no mid-payoff swap);
    - the lower pane's zoom leaves headroom;
    - its path is smoothed;
    - it leans away from people already shown on top.
- **Stream transitions.** The slide or wipe between layouts is cut when no one is speaking over it. Otherwise the first good frame is held, which fixes the empty PiP cam pane.
- **Frame-accurate scene cuts.** Cuts land at the start of the change.
- **Stand-up detection.** In a seated two-shot, a new scene starts where someone gets up.
- **Follow-cam framing.**
  - It opens to a two-shot.
  - It never half-cuts a face.
  - The streamer's face stays between 22% and 75% of the width, so never under the button rail.
- **Burned-in overlays.** The chat column and corner badges (viewer counters) are blurred when the crop has to include them.

**Captions**
- **Re-listening.** Captions are rebuilt by listening again to the final cut audio with the medium model.
- **Repairing the re-listen:**
  - stretches with voice but no words are heard again on their own;
  - low-confidence invented words are dropped;
  - transcript words fill gaps where the re-listen heard nothing.
- **Placement in crowded frames:**
  - a long flash splits in time;
  - the band only needs to be as wide as the text;
  - a flash stays where the last one was while that band is still free;
  - it drops to a smaller size before it would ever touch a face.
- **Faces in both panes.** A face that appears in both panes is avoided in both.
- **Hook timing.** The hook stays up long enough to read.

**Audio and timeline**
- Speech is levelled (dynaudnorm) before loudnorm.
- Each segment ends where the voice decays, so last words aren't clipped.
- Editor cuts drop the words inside them.
- Slivers with no word core are removed.

**Highlights and metadata**
- The clip end runs on into the streamer's reaction.
- Hashtags:
  - the creator's name comes first, saved at download;
  - then the hook's topic words that the clip actually says (e.g. #funkopop);
  - fillers and plural duplicates are dropped.

**Editor (UI)**
- ✂ per caption line cuts it out of the video and the captions.
- "restore all" undoes the cuts.

## What still keeps the clips under 75 (from the audits)

1. **Dead-air removal uses ASR word gaps, so it cuts screams and laughter.** This is the largest remaining loss on the IRL (Shuri) clip: Kai's running and screaming reaction is trimmed. Trim by audio RMS instead, and never cut loud non-speech.
2. **No active-speaker switching.** In two-person scenes the hero pane shows the listener, e.g. Kai while Kevin speaks about 70% of the clip.
3. **Group shots need a tighter, tracked group crop.** The blurred fit leaves faces at about 5% of frame height.
4. **Phrase-aware chunk rules and a ~0.4 s minimum flash.** For example, keep "I'm going to", "this hat" and "right now" together.
5. **Hook copy should tease, not quote, the payoff, and attribute speakers correctly.**
6. **Moment choice.** The Kevin and Funko moments are inherently calm or mild. Auditors score their content (hook, pillar, audio, payoff) around 45/80 even with clean visuals.


## Round 14: edited TV show close-ups ("BAD TASTE: Chocolate Bar Binge", project 62cbbdd18b4e)

The first render crashed in ffmpeg: a speaker crop 832x1478 on a 1920x1080 source. Audits after the fixes: 41 (4 hard fails), then **58 with zero hard fails** (FAIL on score). The content tops out around the mid-60s (soft opening, a confusing "hands!" detour), as the auditor noted.

Engine fixes:
- Speaker crop size lives in `_speaker_crop_size`. It is never taller than 1.3x the source. A close-up past the face cap frames wider, with the extra height as a mirrored, blurred strip at the bottom that fades in (no hard seam). The face is aimed at about 25% in close-ups.
- Split panes must not show the same person twice (`_separate_panes`). A pane is shifted or tightened to keep the other face out. Failing that, the scene becomes a two-shot, else a speaker crop. The lower pane zooms in when the face sits too low to lift.
- A face cut by the show's own frame edge (within 3%) is never the speaker crop's subject.
- Scene cuts: a grey-thumbnail difference finds cuts between same-palette shots, and shots between two clear cuts are kept down to 0.7 s (edited TV cuts every second).
- Guard: a second detection pass at half size for very large faces. "Face lost" is not counted where the source itself shows no face (hands over it). A neckline under a close-up face is not a second face. In speaker scenes a neighbour cut at the side is fine.
- Math gate: a short crowded split (3.5 s or less) with no face-free caption band is shown whole.
- Per clip (fields the UI passes): start 1275.2 on the host's question, end 1301.82 after "It was massive", `rehear: false` (the re-hear garbled the captions here), correction textually -> texturally. Library copy: `output/1797943054_Episode_1_62cbbdd18b4e/03_BAD_TASTE_Chocolate_Bar_Binge.mp4` (guard PASS).

The items left open here were done in round 15.

## Round 15: framing polish on the same clip

Audits: 55, then 55 again. **FAIL on score, zero hard fails both times** (visual_framing 5 then 6). Both auditors put the ceiling from framing alone at about 59-60: the opening question is calm, the title labels the clip instead of teasing it, the "hands!" detour confuses a stranger and the payoff is mild. The library copy has one change after the last audit (captions change height on the cut, not mid-shot), checked by the guard and by eye only.

Engine fixes:
- Split captions sit just above the pane seam, not across it. A caption pushed off its spot skips the seam too.
- Hook banner: when it would jump between quick cuts, it takes one band that is free in every shot it spans and the captions fit around it.
- Close-ups: the crop extends to 1.26x (was 1.3x) and is lifted less, so the blurred strip covers the bottom 20-24% of the frame (platform UI line: 78%). It was up to 28%.
- Quick crowd shots (2 s or less, between real camera cuts) follow one person full-frame instead of a split or a letterbox. A cut where the whole picture changes counts as a clear cut even with matching colours, so a 1 s shot keeps its own framing.
- Lower pane: headroom above the hair, and the other person's shoulder is mostly kept out.
- Captions: no blink on the short side of a cut; a flash too short to read joins the next one; with no free band, the smaller text goes where it covers the least face.
- Guard: lower-pane hair cannot block text above the seam; a jacket read as a face for one sample is ignored; a retry only tightens the moments that failed, so it no longer drops a banner that was fine.

Regression check: Kai clips 03, 04 and 06 re-rendered with the final or near-final engine and pass the guard; 05 passed on an earlier build of this round. 06 was pixel-identical when compared.

Library copy: `output/1797943054_Episode_1_62cbbdd18b4e/04_BAD_TASTE_Chocolate_Bar_Binge.mp4`. Still open: blurred strip on tight close-ups (the source has no more picture there), small arm slivers at the lower pane's edge, little headroom in the lower pane (more of it costs the banner its shared band), captions still change height between a split and a single shot.
