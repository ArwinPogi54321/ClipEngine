# Viral streamer clip playbook

ClipEngine follows this playbook when it picks moments, frames them and captions them for TikTok, Reels and YouTube Shorts. The machine-readable version is [`config/viral_playbook.json`](../config/viral_playbook.json), which `clipengine/engine/playbook.py` loads at runtime. Change numbers there, not in code.

> **About the evidence.** Most published numbers about short-form video come from tool vendors such as OpusClip, CapCut, Eklipse and Kapwing, and they disagree. Those numbers are not platform specifications. Where sources disagree, the engine takes the most conservative value, and the reasoning is written down here. Sources are listed at the end.

---

## 1. 9:16 layout templates for streamer footage

| Mode | When the engine picks it | Canvas recipe (1080×1920) | Where captions go |
|---|---|---|---|
| **A: PiP split** | A persistent, small face sits in a fixed corner or edge box (a webcam overlay) over gameplay, a browser or a reaction video | Top pane **38%** (range 35–42%) holds a tight crop of the webcam box, face centred at ~46% of the pane with headroom. Bottom **62%** holds the content: a 4:3 crop that avoids the webcam, fitted over a blurred fill so on-screen text stays readable | **On the seam**, centred ~42.5%, just under the facecam. The hook banner goes just below, at ~49.5% |
| **B: Speaker crop** | One dominant face: talking head, IRL, podcast single shot | A 9:16 crop that tracks the face with EMA/Gaussian smoothing and a dead zone (it ignores micro-jitter and hard-cuts on speaker turns). The **eye line sits at 28–38%** from the top. If the face is low in the source, the engine zooms in (up to 2×) so the crop can move up | **Below the chin** with ≥4% clearance, above the 78% line, typically 64–74%. The hook banner goes above the head when there is room; otherwise below the captions |
| **C: Multi-speaker** | Two faces present at the same time in a wide shot | Stacked 50/50, one face per pane, each centred at ~44% of its pane | On the 50% seam, between the two people |
| **C: Group / 3+** | Three or more faces | Speaker crop on the most active face, with hard cuts on switches | Below that person's chin |
| **Screen only** | No face in the scene | A 4:3 crop of the content fitted at the top over a blurred fill, never an aggressive 9:16 crop of text-heavy content | ~72% |

Framing is decided **per scene**. Hard camera cuts are found with an HSV-histogram content detector, the same method as PySceneDetect's ContentDetector. Framing state resets at every cut, so the virtual camera never pans across an empty wall into the next shot. The webcam box can also be drawn **once per VOD** in the Studio, and every clip from that stream then locks onto it.

Practitioner consensus (Eklipse, StreamLadder, CapCut):
- Stack the facecam above the gameplay.
- Give more area to whichever element carries the joke: a reaction-driven clip gets a bigger facecam.
- Use a blurred-background fit when a 9:16 crop would cut important screen content.

## 2. Why streamer clips hit 1M+ views

1. **The 0–3 s hook decides retention.** Platforms judge early holds, and vendors cite decision points as early as 1.5 s. The clip must open on the action or on a complete, curiosity-raising sentence. It must not open on "and so…" or on three seconds of breathing.
2. **Audio tells you where the moment is.** Shouting, laughter, rage and hype show up as RMS energy bursts. A dramatic pause right before an explosion (silence → spike) is the classic punchline shape. Energy-threshold peak detection is a reasonable baseline for laughter and reaction moments: a 2024 LREC study reached an F-score of about 0.71–0.81. It works better combined with language signals, which is how ClipEngine uses it.
3. **The four viral pillars.** A clip needs at least one, and the best clips stack two:
   - **Unexpected event or crazy turn:** a pattern interrupt, twist, contradiction or reversal.
   - **Strong emotion or relatability:** an instant laugh, rage, awe, "that's me", or a polarising take people argue about in the comments and send to group chats.
   - **New or savable information:** a surprising number, reveal or hack, or a misconception broken.
   - **Tight flow:** fast storytelling, a clean loop, zero dead air.
4. **Standalone and complete.** A stranger who never saw the stream must understand it, so keep half a sentence of setup if needed. End right after the payoff lands and cut the trailing ramble.

## 3. Subtitle ergonomics

- **2–4 words per flash.** Vendors range from 2–4 to 5–7. Research on deaf and hard-of-hearing viewers favours longer lines for long-form viewing. Short-form viewers scan, so the engine takes the punchy end of that range.
- **Active-word highlight:** a colour shift (white → yellow) rather than boxes or underlines.
- **One bold sans-serif** (Arial Black by default) with a dark ~6 px stroke and a soft 3 px shadow. No opaque blocks behind the words.
- **Placement is decided per layout:**
  - On the seam in a split-screen.
  - Below the chin for a talking head.
  - Never on a face.
- **Safe zones.** Vendors disagree. Bottom blocks range from 310 to 670 px and right rails from 120 to 210 px. The engine uses one conservative rule set for all three platforms:
  - **Bottom 22%** (y > 78%, about 422 px) is forbidden.
  - **Right 14%** (x > 86%) is forbidden.
  - **Top 12%** is forbidden.
- **Spelling.** Names and slang are corrected from a vocabulary list in the playbook. Whisper also gets the names as hotwords, and the Studio caption table allows fixes before export.

## 4. Anti-slop discipline

Campaign clips usually pay per 1,000 approved views (around $0.20–$6 CPM, with per-clip caps), and brands reject low-quality submissions. Good clips get there through **strong moments, zero dead air and clean readability**, not through effects:

- No emoji rain, zoom-punches on every word, sound-effect spam or stock B-roll.
- One hook banner, first 3 seconds only.
- Captions never cover faces or platform UI.
- Mid clips are **hidden behind "Show Skipped"** instead of being shipped.

## 5. How the engine turns this into numbers

The **100-point virality score** has six parts:

| Part | Points |
|---|---|
| `opening_hook` | 25 |
| `viral_pillar` | 25 |
| `audio_energy` | 15 (measured) |
| `narrative_payoff` | 15 |
| `pacing_density` | 10 (measured) |
| `visual_framing` | 10 (measured from the framing plan and the post-render face/caption check) |

It triages each clip:
- **Ready:** 80 or more.
- **Quick Fix:** 60–79, with exact fix notes.
- **Skip:** under 60, hidden by default.

Average clips are calibrated to score 45–65.

## Sources

- [YouTube Shorts, Reels and TikTok safe zones (Reap)](https://reap.video/blog/short-form-video-safe-zones)
- [Social media safe zones guide (AdaptlyPost)](https://adaptlypost.com/blog/social-media-safe-zones-2026-complete-guide)
- [Best caption placement for short-form video (BlitzCut)](https://blitzcutai.com/blog/best-caption-placement-short-form-video)
- [TikTok safe zone checker (Revid)](https://www.revid.ai/tiktok-safe-zone)
- [How to edit Twitch clips for TikTok (StreamLadder)](https://www.streamladder.com/blog/how-to-edit-twitch-clips-for-tiktok)
- [How to make gaming videos on TikTok (Eklipse)](https://blog.eklipse.gg/streaming-tips/beginner-guide/how-to-make-gaming-videos-on-tiktok.html)
- [Turn Twitch clips into TikToks (Fluxnote)](https://fluxnote.io/guides/how-to-turn-twitch-clips-into-tiktoks)
- [8 things viral TikToks do in the first 3 seconds (OpusClip)](https://www.opus.pro/blog/viral-tiktoks-first-3-seconds-2026)
- [The science of hooks (OpusClip)](https://www.opus.pro/blog/the-science-of-hooks)
- [TikTok caption & subtitle best practices (OpusClip)](https://www.opus.pro/blog/tiktok-caption-subtitle-best-practices)
- [Caption timing and viewer attention (CapCut)](https://www.capcut.com/create/caption-timing-viewer-attention)
- [Caption line length study for DHH viewers (NSF PAR)](https://par.nsf.gov/servlets/purl/10253921)
- [Laughter detection in stand-up comedy (LREC 2024)](https://aclanthology.org/2024.lrec-main.1037)
- [Multimodal livestream highlight detection, PhD thesis (University of York)](https://etheses.whiterose.ac.uk/32406)
- [Content Rewards mega clipping guide](https://contentrewards.com/blog/mega-clipping-guide-content-rewards)
- [Whop Content Rewards fees and payouts (ClipSpeed)](https://www.clipspeed.ai/blog/whop-content-rewards-clipping-guide.html)
