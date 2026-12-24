# ClipEngine handoff

State of the project on 24 December 2026. Written for whoever picks it up next, a person or a new Claude session.

Read this first, then:
- `README.md`: install, features and settings
- `CLAUDE.md`: the rules for working on the code
- `docs/qa_reports/01_overhaul_results.md`: every audit score and engine fix, round by round

## 1. What it is

ClipEngine runs on your own PC and does two jobs:

1. **Clipping Studio.** Takes a long video (YouTube link, direct link or local file), finds the best moments and renders vertical 1080x1920 clips. It handles framing, word-by-word captions, a title banner, silence trimming and loudness.
2. **Campaign Radar.** Watches clipping-campaign sites and pings you when a new one matches your filters. "Clip This" turns a campaign into a preset with its hashtags, mentions, disclosure and watermark.

It started from the open-source [AI-Youtube-Shorts-Generator](https://github.com/Anil-matcha/AI-Youtube-Shorts-Generator) and was rebuilt to work locally, with no paid API needed. The backend is Python (FastAPI) and the frontend is React.

## 2. Main focus and where we are

**The goal:** vertical clips good enough to post to paid clipping campaigns, with a real chance of going viral and earning payouts. Everything else in the app supports that.

**The main thing holding it back is moment choice.** Framing took most of the work and is now mostly solved. The latest auditors said perfect framing alone would add only about 5 points to the clip they reviewed. What costs points now is calm openings, titles that label the clip instead of teasing it, and mild payoffs.

**Right now:** nothing is half-finished. The last requests were the Accounts page and the private GitHub repository, and both are done.

**Working**
- The full path from video to finished clip, in the app and on the command line.
- Campaign Radar. All five sources answered on 23 December: Content Rewards, Vyro, Clipster, Clipping.net and Promote.fun.
- Notifications, the clip library, campaign presets and the Quick-Fix editor.
- The Accounts page, which saves TikTok, YouTube and Instagram accounts and opens each in its own browser window.
- All 160 automated tests passed and the frontend built on 23 December, with the Accounts page included.

**Not where we want it yet**
- **Clip quality.** The bar is a score of 75 with zero hard fails from an independent visual audit. **One clip has passed: `06_RDJ_Touches_Kais_Setup`, at exactly 75.** The six others with a score on record last got between 50 and 62.
- **No promise of views or payouts.** The tool can make clean clips that follow a campaign's brief. It can't guarantee they go viral or get paid.

**Not tested**
- Signing in to a real account from the Accounts page, and the browser still being signed in next time.
- Installing from the zip on a different PC.

## 3. Do these next

1. **Re-render the Episode 2 clips you want to keep.** All ten in `output/1797966870_Episode_2_14ed6a5c45c6/` were made with the engine as it was before the last framing fixes. Four failed the app's own framing check: `01_Cocktail_Snake`, `02_Pointing_Game`, `07_Unexpected_revelation` and `10_Overcooked_Dish`. None of the ten has had a visual audit.
2. **Improve moment choice and titles.** This is the biggest gain available. See section 8.
3. **Try the Accounts page with one real account.** Add it, press Open, sign in yourself, close the window, then open it again to check it remembered you.
4. **Rebuild the zip before sharing it.** `E:\Clipping engine\ClipEngine.zip` was built at 3:43 AM on 23 December. It lacks the latest framing fixes, the Accounts page and this file. Section 9 says what to leave out.

The app was restarted on 24 December at 12:36 PM, so it already has the latest framing fixes and the Accounts page.

## 4. Running it

Start the app by double-clicking `start.bat`. It opens http://127.0.0.1:8765. Keep its window open while you use the app.

From a terminal in the `ClipEngine` folder:

```powershell
.venv\Scripts\python main.py serve
```

```powershell
.venv\Scripts\python main.py clip "<link or file>" --num-clips 3
```

```powershell
.venv\Scripts\python main.py health
```

**This PC**

| Part | Detail |
|---|---|
| System | Windows 11, GTX 1660 SUPER (6 GB) |
| Python | 3.11 in `.venv`. **Its base is inside the Spyder install (`%LOCALAPPDATA%\spyder-6`), so uninstalling Spyder breaks ClipEngine.** |
| FFmpeg | Installed with winget; hardware encoding (NVENC) works |
| Highlight AI | Ollama with `qwen2.5:7b` (4.7 GB) |
| Captions | Whisper; `auto` picks `small` on this GPU |

The AI models are not in the zip. README section "AI models (not in the zip)" covers downloading and connecting them.

## 5. How a clip gets made

1. **Download or import** the video (`engine/downloader.py`).
2. **Transcribe** with a time for every word (`engine/transcriber.py`).
3. **Pick moments** with the AI model plus audio energy. Without a model, a built-in scorer takes over (`engine/highlights.py`, `engine/prosody.py`).
4. **Plan the framing** for each camera shot (`engine/layout.py`, `engine/framing.py`).
5. **Place captions and the banner** clear of faces and of the platform's buttons (`engine/subtitles.py`, `engine/captionbox.py`).
6. **Render, then check the result.** The "guard" looks for lost faces, text on faces, text in unsafe areas and dead air. It fixes and re-renders up to twice, for three attempts in all (`engine/render.py`).

If the third attempt still fails, the clip is saved anyway with `guard_ok: false` in its `.json` file. So a clip appearing in the library does not mean it passed.

**Layouts**

| Mode | Used for |
|---|---|
| Speaker | One person, 9:16, follows whoever is talking |
| Split | Two people, one in each half |
| PiP | Webcam above, shared screen below |
| Follow-cam | A streamer walking around, tracked full-frame |
| Two-shot / screen | Whole picture over a blurred background |

Framing and caption numbers are in `config/viral_playbook.json`. The app and command line use the same engine, so a fix in `clipengine/engine/` reaches both after a restart.

**Per-clip settings worth knowing**

| Field | What it does |
|---|---|
| `cuts` | Removes a stretch of the clip |
| `holds` | Keeps a silent moment that would be trimmed |
| `corrections` | Fixes misheard words |
| `rehear: false` | Skips the second listening pass, which can invent words over crowd noise |
| `scene_overrides` | Forces a layout for one shot |
| `end_beat: "black"` | Freezes, then cuts to black |

## 6. Where files live

| Path | Contents |
|---|---|
| `clipengine/engine/` | The clipping engine |
| `clipengine/radar/` | Campaign Radar, with one adapter per site |
| `clipengine/server.py`, `db.py`, `jobs.py` | Web API, database, job queue |
| `frontend/src/views/` | Studio, QuickFix, Library, Radar, Accounts and Settings pages |
| `clipengine/accounts.py` | Account switcher: opens each account in its own browser profile |
| `config/viral_playbook.json` | Tunable numbers |
| `scripts/prep_qa.py` | Builds the package a visual audit needs |
| `.claude/agents/clip-qa-supervisor.md` | The auditor's instructions |
| `tests/` | Automated tests |
| `data/` | **Private:** settings, API keys, cookies, database, downloads, projects, and browser sign-ins in `browser_profiles/` |
| `output/` | Rendered clips |

**GitHub and version history**
- The code is in a private repository: https://github.com/ArwinPogi54321/ClipEngine
- On this PC the work is on the branch `clipengine`, and it pushes to `main` on GitHub. The local `main` branch is still the original project's code.
- `origin` is your repository. `upstream` is the original author's, with pushing to it turned off on purpose.
- Commits in this folder use the ArwinPogi54321 account with the email hidden. Other projects on this PC still use the older Git name and email.
- `.env`, `data/` and `output/` are ignored, so settings, keys, projects and rendered clips are not on GitHub and need their own backup.

### The Accounts page

- Add an account by platform and handle, then press Open. It opens in Chrome, Edge or Brave with its own profile, so accounts never mix.
- You sign in yourself the first time. ClipEngine never asks for, sees or stores passwords.
- The sign-ins live in `data/browser_profiles/`. Anyone with that folder may be able to use the accounts.
- Removing an account deletes its saved sign-in. Close its window first, or the app will refuse.
- It only opens accounts. It does not post, schedule or automate anything.

## 7. What happened so far

| When (local time) | What |
|---|---|
| 21 Dec | Built the engine, the web app and the radar. Made the first share zip. Added YouTube cookie sign-in for age-restricted videos. |
| 21 Dec | Found the Spyder dependency while checking the install after a C: drive clean-up. |
| 21–22 Dec | Quality overhaul, because early clips cropped people out, covered faces with captions and picked dull moments. Added the visual audit system, face-aware captions, person tracking and the render guard. |
| 22 Dec | Many audit rounds on a hard source: the 'Meeting the Avengers' stream, with one wide moving camera, a crowd and burned-in chat. The RDJ clip passed at 75. |
| 22 Dec | Fixed a crash on tight TV close-ups, where the crop came out taller than the video. Then fixed the framing for edited shows. |
| 23 Dec | README instructions, including AI model setup, and a new zip. |
| 23 Dec | Framing polish: captions off the split line, a steady banner, less blur, full-frame crowd shots and no caption flicker. |
| 23 Dec, evening | Wrote this handoff and committed the project to git for the first time. |
| 23 Dec, evening | Added the Accounts page. It began as a long multi-account manager spec, and you cut it down to a simple switcher. |
| 23 Dec, evening | Created the private GitHub repository and pushed. The commits first showed another account, so both were rewritten under ArwinPogi54321. No files changed. |

**Decisions you made**
- Keep the video full-frame 9:16 and track the streamer.
- Every fix must reach the app, not just one clip.
- Accounts: only save them and open them with one press. The rest of the multi-account spec was dropped.
- GitHub: private, under ArwinPogi54321, and keep the existing repository instead of making a new one.
- Rebuilding the zip was put off on 23 December.

**Audit results**

| Clip | Last audit | Notes |
|---|---|---|
| 06 RDJ Touches Kai's Setup | **75 PASS** | The only pass |
| 03 Shuri Loves Kai | 62 (best 74) | Kai runs far from the camera |
| 01 Kevin Last Hat | 62 (best 72) | Calm moment |
| 02 Funko Pop Roast | 59 (best 62) | Mild moment |
| 05 Real Doctor Doom | 59 (best 66) | Kai lost while crouching |
| BAD TASTE: Chocolate Bar Binge | 55 (best 58) | Clean of hard fails, mild moment |
| 07 Avengers Don't Have Internet | 50 (best 60) | Clean picture, calm moment |
| 04 Captain Calls Kai a Bad Actor | No score on record | Passes the guard |
| 08 Mackie Sees His Memes | Not audited | Fails the guard: 20+ people in the room |

Scores vary by about 10 points between auditors, even on nearly identical renders.

Clips 01 to 08 are in `output/Kai_Avengers_QA/`. The 23 December re-renders of 03, 04, 05 and 06 were only regression checks and were not copied there, so that folder still holds the earlier versions.

**The chocolate clip.** The newest version is `output/1797943054_Episode_1_62cbbdd18b4e/04_BAD_TASTE_Chocolate_Bar_Binge.mp4`. It passes the guard. One small caption change came after its last audit. Its settings: start 1275.2, end 1301.82, `rehear: false`, correction "textually" to "texturally". Ending any later catches the next shot, which starts at 1301.84.

## 8. Known problems and next steps

**Clip quality, most useful first**
1. **Better moments and titles.** Auditors keep naming calm openings, titles that label the clip instead of teasing it, and mild payoffs. Improve `highlights.py`, or choose moments by hand.
2. **Two-person scenes can show the listener.** In the chocolate clip only the woman is on screen from about 0:16 to 0:22. Watch that part and check nobody else is speaking.
3. **Phrases split awkwardly**, such as "TEXTURALLY IT'S OUT" / "OF THIS WORLD".
4. **Blur under tight close-ups.** It covers the bottom 20–24% of the frame, mostly behind the platform's buttons. The source has no more picture there.
5. **Lower split pane.** There is little space above the hair and sometimes a sliver of the other person's arm. Raising the headroom was tried and it removed the title banner.
6. **Captions change height** between split and single shots.
7. **Very crowded rooms** may leave no face-free place for a caption.

**Project**
- Campaign sites change and may block automated requests. A blocked site shows as `blocked`; use Manual import for it.

## 9. Rules to keep

- **Clip work isn't finished until it passes the visual audit:** 75 or more and zero hard fails. The steps are in `CLAUDE.md`. If a clip can't get there, say so and give the score.
- **Fix the engine, not one clip**, so the app gets the fix too. Then re-render older clips to check nothing else broke.
- **Prefer full-frame 9:16** when a streamer is talking, and track them when they move.
- **Run the tests and frontend build** after code changes:

```powershell
.venv\Scripts\python -m pytest -q
```

```powershell
npm --prefix frontend run build
```

- **Never try to get past bot walls, CAPTCHAs or logins** on campaign sites, TikTok, YouTube or Instagram. That includes automated sign-in.
- **Never store passwords, session tokens or cookies** in the accounts table.
- **Commit or push only when asked.**
- **Keep private data private.** Never share or print anything from `data/` or `.env`.
- **When building a zip, leave out** `.env`, `data/`, `output/`, `.venv/`, `node_modules/`, `frontend/dist/`, caches, logs and videos. Search the result for keys, cookies and email addresses before sending it.

## 10. Prompt for a new Claude session

> Read HANDOFF.md, CLAUDE.md and the last two rounds in docs/qa_reports/01_overhaul_results.md. The main focus is stronger moments and titles. Tell me which clips fail the guard, then suggest how to improve moment choice and which moments to render next. Don't change any code yet.
