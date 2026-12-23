# ClipEngine

A local-first AI clipping engine with a campaign radar. It turns long videos into vertical 1080×1920 shorts with word-by-word captions, and it watches clipping-campaign marketplaces so it can ping you the moment a campaign you can join goes live.

It started as a fork of [Anil-matcha/AI-Youtube-Shorts-Generator](https://github.com/Anil-matcha/AI-Youtube-Shorts-Generator) (MIT) and has been mostly rewritten. Everything runs on your machine. There is no hosted API and no per-clip credits. A cloud LLM is used only if you add your own OpenAI or Gemini key.

## First run (from the zip)

1. **Unzip** the folder somewhere with a few GB free (videos and renders live inside it). A short path such as `C:\ClipEngine` avoids Windows path-length trouble.
2. **Install the tools** in the table below: Python 3.11, Node.js and FFmpeg. Ollama is optional. On Windows, run these in PowerShell and then open a new terminal so the PATH updates:
   ```powershell
   winget install Python.Python.3.11
   winget install OpenJS.NodeJS
   winget install Gyan.FFmpeg
   ```
3. **Start it.** Double-click `start.bat` (Windows), or run `./start.sh` (macOS / Linux). The first start takes 5–15 minutes: it installs the Python packages, builds the UI and downloads the face model. Later starts take seconds.
4. **Open http://127.0.0.1:8765.** The browser usually opens by itself.
5. **Check Settings → Dependency health.** Everything should be green. Fix anything red before clipping (usually FFmpeg missing from PATH: reopen the terminal after installing it).
6. **Make your first clips:** Studio → paste a YouTube link or drop a video file → **Analyze** → review the suggested clips → **Render**. Finished clips are in **Library**, and on disk in `output/`.

Nothing personal ships in the zip: no `.env`, no `data/` (settings, API keys, cookies, the campaign database) and no videos. Your copy creates its own on first run.

## AI models (not in the zip)

The zip includes only the two tiny face-detection models in `models/`. The two big models are downloaded separately, because they are gigabytes in size and are stored outside the project folder.

| Model | What it does | Size | Needed? |
|---|---|---|---|
| Ollama LLM (`qwen2.5:7b`) | picks highlight moments, writes titles and hashtags | 4.7 GB | Optional (it falls back to a built-in scorer) |
| Whisper (faster-whisper) | turns speech into word-timed captions | 0.15–1.5 GB | Yes (downloads itself) |

### 1. Ollama: the highlight AI

1. Install Ollama from https://ollama.com/download, or on Windows:
   ```powershell
   winget install Ollama.Ollama
   ```
   It runs in the background (a llama icon in the tray) and listens on `http://localhost:11434`.
2. Download the model (4.7 GB, one time):
   ```powershell
   ollama pull qwen2.5:7b
   ```
   On a GPU with less than 6 GB, or with no GPU, use the smaller `qwen2.5:3b` (about 2 GB) instead.
3. Check it's there:
   ```powershell
   ollama list
   ```
4. Connect ClipEngine:
   - Open **Settings → Highlight AI**.
   - Set the provider to **Ollama** (or leave it on **Auto**, which tries Ollama first).
   - Make sure **Ollama model** matches what you pulled (e.g. `qwen2.5:7b` or `qwen2.5:3b`).
   - Leave the URL as `http://localhost:11434` unless Ollama runs on another machine.
   - Save.
5. Confirm in **Settings → Dependency health**: the LLM row should say `using ollama` and `Ollama up (1 models)`.

The same settings can go in `.env` instead: `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen2.5:7b`, `OLLAMA_URL=http://localhost:11434`.

**No Ollama?** Two alternatives:
- Paste an OpenAI or Gemini API key in **Settings → Highlight AI**. These are paid, cloud-based and billed to your key.
- Leave it alone: the **heuristic** scorer works offline with no model, though its picks are weaker.

### 2. Whisper: speech to captions

Nothing to install: the right Whisper model downloads automatically the first time you analyze a video. That needs internet once. Later runs work offline.

- **Which model:** `auto` picks `small` on an NVIDIA GPU and `base` on CPU. Change it in **Settings → Transcription & rendering** (`tiny` … `large-v3`). Bigger models are more accurate and slower.
- **Where it is stored:** your Hugging Face cache, `%USERPROFILE%\.cache\huggingface\hub` on Windows or `~/.cache/huggingface/hub` on macOS / Linux.
- **To download ahead of time** (e.g. before going offline), run this from the ClipEngine folder:
  ```powershell
  .venv\Scripts\python -c "from faster_whisper import WhisperModel; WhisperModel('small'); WhisperModel('base')"
  ```
- **For GPU speed:** the launcher installs the NVIDIA libraries when it finds an NVIDIA GPU. If **Settings → Dependency health** shows Whisper on `cpu` although you have one, run `.venv\Scripts\pip install -r requirements-gpu.txt` and restart.

### 3. Face detection

Already included (`models/face_detection_yunet_2023mar.onnx`, `models/blaze_face_short_range.tflite`). If either file is deleted, it downloads again by itself.

## Quick start

**Windows:** double-click `start.bat`, or run it from a terminal:

```powershell
.\start.bat
```

**macOS / Linux:**

```bash
./start.sh
```

The launcher does the following, then opens **http://127.0.0.1:8765**:

1. Finds Python 3.10–3.12 and creates `.venv`.
2. Runs `scripts/bootstrap.py`. Bootstrap is idempotent and only reinstalls what changed:
   - pip requirements, plus CUDA libraries for faster-whisper if `nvidia-smi` is found
   - Playwright Chromium
   - the MediaPipe face model
   - `.env` copied from `.env.example`
   - `npm install` and `npm run build` for the UI
3. Starts the server.

You need these installed first:

| Tool | Why | Install |
|---|---|---|
| Python 3.10–3.12 | backend (3.13+ lacks some wheels) | python.org or `winget install Python.Python.3.11` |
| Node.js 18+ | builds the UI | nodejs.org or `winget install OpenJS.NodeJS` |
| FFmpeg + ffprobe (with libass) | all rendering | `winget install Gyan.FFmpeg` / `brew install ffmpeg` / `apt install ffmpeg` |
| Ollama *(optional)* | free local highlight AI | ollama.com, then `ollama pull qwen2.5:7b` (see *AI models* above) |

To start the server without the launcher once the venv is set up:

```powershell
.venv\Scripts\python.exe main.py serve
```

## What's inside

### Clipping Studio
- **Sources:**
  - YouTube and anything else yt-dlp supports
  - direct `.mp4` links
  - local files and whole folders
  - drag-and-drop upload
- **Transcription:** faster-whisper with word timestamps and VAD.
  - It picks the GPU automatically: `small` at int8_float16 on CUDA, or `base` at int8 on CPU.
  - A CUDA test run happens before committing to the GPU; if it fails, it falls back to CPU.
  - Transcripts are cached.
- **Highlight AI:** `ollama`, `openai`, `gemini`, `heuristic` or `auto`.
  - `auto` tries Ollama, then an OpenAI key, then a Gemini key, then the heuristic.
  - The heuristic scorer needs no model. It combines audio-energy z-scores, hook phrases, speech density and clean sentence endings.
  - Any LLM error or timeout falls back to the heuristic, so analysis never dead-ends.
  - Long videos are chunked.
  - A campaign brief, if loaded, is added to the prompt.
- **Editing:** every highlight can be changed before rendering: start and end (or set from the playhead), hook text, and layout per clip.
- **Layouts:**
  - `auto-speaker-crop`: tracks faces with MediaPipe (Haar cascade as fallback) and picks the active speaker from mouth motion. Switches use hysteresis, and the crop path is smoothed with a dead-zone, a Gaussian and a velocity clamp.
  - `split-screen`: shows the two most prominent faces stacked.
  - `blurred-bg-fit`: fits the whole frame over a blurred fill.
- **Render:**
  - 1080×1920 H.264/AAC at 30 or 60 fps; NVENC when available, else libx264.
  - Dead air is removed between words.
  - Audio is loudness-normalised to −14 LUFS.
  - ASS captions highlight the active word with a pop, inside TikTok/Reels/Shorts safe zones.
  - An optional 3-second hook banner.
- **Campaign presets:**
  - watermark PNG with position, opacity and scale
  - required hashtags and mentions
  - a paid-partnership disclosure toggle (on-screen tag plus `#ad`)
  - the brief, which is passed to the AI
- **Output:** each clip gets an `.mp4`, a `.json` metadata card and a `.txt` card. The cards hold hook, score, reason, and ready-to-paste TikTok, Instagram and YouTube captions with hashtags.

### Campaign Radar
- A background monitor (every 10 min by default) stores campaigns in SQLite (`data/clipengine.db`).
- **Adapters:**

  | Source | Method |
  |---|---|
  | Content Rewards (primary) | Next.js flight data from `/c/discover`, plus per-campaign detail enrichment (cached for 24h) |
  | Vyro | page data |
  | Clipster | public JSON API |
  | Clipping.net | HTML cards, HTTP only |
  | Promote.fun | public Convex query API |
  | Custom sources | any JSON, RSS/Atom or HTML URL, added from the UI |

- **Default filters:**
  - min followers = 0
  - no application required
  - clipping campaign type
  - remaining budget > 0 and active
  - optional: min CPM, platforms, keywords

  All filters can be edited in the UI. Changing them re-evaluates stored campaigns.
- **Pings:** only for **new** matches, never repeats.
  - The first poll of each source records a silent baseline, so you aren't flooded at install.
  - Pings go to the UI (live SSE toast, sound and badge) and as a desktop notification.
  - Discord webhook and Telegram bot are optional.
- **Clip This:** builds a campaign preset (hashtags, mentions, disclosure, brief) and opens the Studio with it loaded.
- **Manual import:** paste a campaign URL or brief text. It works for any site, including blocked ones.

#### Blocks and bot walls
Adapters use plain HTTP or JSON first. A headless browser is used only for pages that need JavaScript to render. **ClipEngine never tries to get past Cloudflare or Vercel challenges, CAPTCHAs or logins.** When a site shows one:

- that adapter's tile turns `blocked` with the reason;
- its stored campaigns are kept;
- the other adapters keep running;
- you can use **Manual import** for anything you find in your own browser.

### Library & Queue
- Live job queue: progress, logs, cancel.
- Every rendered clip with preview, copy-caption buttons, open folder, download and delete.

### Accounts
Save your TikTok, YouTube and Instagram accounts and open any of them with one press.

- Each account opens in its own Chrome, Edge or Brave window, so accounts never mix.
- The first time, sign in yourself in that window. The browser keeps you signed in after that, until the platform signs you out.
- ClipEngine never sees or stores your passwords.
- Sign-ins live in `data/browser_profiles/`. **Never share your `data/` folder:** anyone who has it may be able to use your accounts.
- Removing an account also deletes its saved sign-in from this PC. Close its window first.

### Downloads: age-restricted YouTube videos
YouTube only serves age-restricted, members-only and private videos to a signed-in account. **Settings → Downloads** lets ClipEngine download as you:

- **Upload a cookies.txt.** This is the most reliable option on Windows.
  1. In Chrome or Edge, install a cookies.txt exporter such as "Get cookies.txt LOCALLY".
  2. Open a private window and sign in to YouTube.
  3. Export the cookies for youtube.com, then close that window.
  4. Upload the file.
- **Or use a browser's login directly.** Firefox works. Recent Chrome and Edge on Windows encrypt their cookies so other programs can't read them.
- **Check access** tests any link without downloading it. It tells you whether the video will download and, if not, what to do.

Cookies are saved only in `data/youtube_cookies.txt` and are sent only to YouTube. You can also set them with `YTDLP_COOKIES_FILE` or `YTDLP_COOKIES_FROM_BROWSER` in `.env`.

### Settings
- Health check for ffmpeg, libass, NVENC, GPU, Whisper, face tracking, yt-dlp, Playwright and LLM.
- Choice of LLM, Whisper and render settings.
- Radar interval and adapters; notification channels with a test ping.
- Campaign preset editor.
- API keys and webhook URLs are stored locally in `data/settings.json` and masked in the UI.

## Making clips that look right

The renderer reframes 16:9 video to 9:16 by itself, scene by scene:

- **Speaker:** a 9:16 crop that follows whoever is talking. In a tight close-up it frames a little wider, with a soft blurred strip at the bottom, so the caption gets a band under the chin.
- **Split:** two people get a pane each. If they sit too close to separate (the same person would show in both panes), it uses one frame for both, or follows the speaker.
- **Facecam / PiP:** a streamer's webcam on top, the game or screen below.
- **Follow-cam:** IRL streams where the streamer walks around.
- **Screen:** the shot shown whole over a blurred fill (no faces, or a short crowded cutaway).

Captions are 2–4 words per flash. They never cover a face and stay out of the TikTok / Reels UI zones (the bottom 22% and the right-hand button rail). After each render a **guard** re-checks the output video. If a face is lost or a caption touches a face, it re-plans and renders again (up to 3 attempts). The job log says what it changed.

### Per-clip controls

In **Studio**, open a clip to edit it before rendering:

- **Start / end:** start on a complete sentence and end right after the payoff. This matters more than anything else for watch time.
- **Hook text:** the title banner shown for the first seconds.
- **Layout per scene:** override the automatic choice (speaker, split, facecam, screen) for any scene.
- **Cuts:** remove stretches inside the clip.
- **Caption text:** fix words in the caption table.

A few advanced per-clip fields have no UI control yet. You can pass them in a render request (see `clipengine/engine/pipeline.py`):

- `corrections`: a word map such as `{"textually": "texturally"}`;
- `rehear`: set it to `false` when the re-transcribed captions come out garbled (crowd noise, people talking over each other);
- `end_beat`: `"black"` cuts to black at the end;
- `holds` and `scene_overrides`.

### Visual QA (for development)

`python scripts/prep_qa.py "output\...\clip.mp4"` writes a `<clip>_qa/` folder:

- 8 frames with rulers;
- `qa_sheet.png`;
- `qa_meta.json`, with face/caption overlap measured.

`.claude/agents/clip-qa-supervisor.md` is the strict rubric that Claude Code uses to audit clips. A clip passes at a score of 75 or more with zero hard fails. `docs/qa_reports/01_overhaul_results.md` has the history of scores and engine fixes.

**No tool can promise views or payouts.** A passing clip is well framed and readable; the moment you pick decides the rest.

## Configuration

`.env` sets the startup defaults (see `.env.example`). Values saved in the Settings page are stored in `data/settings.json` and take precedence. The most useful ones:

| Variable | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `ollama`, `openai`, `gemini`, `heuristic` or `auto` |
| `OLLAMA_MODEL` | `qwen2.5:7b` | any pulled Ollama model |
| `LLM_TIMEOUT_S` | `300` | after this, falls back to the heuristic |
| `WHISPER_MODEL` | `auto` | `tiny` … `large-v3` |
| `RENDER_ENCODER` | `auto` | `h264_nvenc` or `libx264` |
| `RADAR_POLL_MIN` | `10` | minutes between polls |
| `CLIPENGINE_PORT` | `8765` | |
| `CLIPENGINE_HOME` | repo folder | where `data/` and `output/` live |

## Command line

```bash
python main.py serve                       # web app (default)
python main.py clip "https://youtu.be/…" --num-clips 3 --layout auto-speaker-crop --fps 30
python main.py clip D:\videos\podcast.mp4 --provider heuristic --preset-json preset.json --out D:\shorts
python main.py radar                       # poll all adapters once and print results
python main.py health                      # dependency check
```

Clips go to `output/<title>_<project>/NN_<hook>.mp4`, each with its `.json` and `.txt` metadata card.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

- `tests/test_filters.py`, `tests/test_db_dedup.py` and `tests/test_adapters.py` cover filters, SQLite dedup and ping-once logic, and adapter parsing on payloads shaped like the real ones. They also check that a bot wall reports `blocked` and never launches the browser.
- `tests/test_api.py` covers every endpoint, settings masking, presets, watermark upload, manual import, custom sources, filter re-evaluation, and a full analyze → render job.
- `tests/test_engine_e2e.py` builds a synthetic 20s speech video (`scripts/make_test_video.py`), transcribes it, and renders all three layouts. It then uses ffprobe to check 1080×1920 output, video and audio streams, non-zero size, watermark pixels, caption safe zones and silence trimming.
- `tests/test_live_probe.py` hits the real sites. Skip it with `CLIPENGINE_SKIP_LIVE=1`, or with `-m "not live"`.

## Troubleshooting

- **Highlights say `heuristic` even though Ollama is running.** The LLM timed out or returned bad JSON. Check the job log. On a 6 GB GPU, other GPU-heavy apps such as games can slow a 7B model to under 1 token/s; close them, raise `LLM_TIMEOUT_S`, or use a smaller model like `qwen2.5:3b`.
- **Whisper on CPU although you have an NVIDIA GPU.** Run `pip install -r requirements-gpu.txt` inside `.venv`, then open Settings → Health.
- **An adapter shows `blocked`.** That's the site's bot protection; the next poll often works. In the meantime, use Manual import.
- **No desktop notifications.** Check Windows *Settings → System → Notifications*, then use **Send test ping** in Settings.
- **"Sign in to confirm your age".** The video is age-restricted; see *Downloads* above.
- **Port in use.** Set `CLIPENGINE_PORT` in `.env`.

## Layout

```
main.py                 CLI entry (serve | clip | radar | health)
clipengine/engine/      downloader, transcriber, llm, highlights, audio, framing, subtitles, render, metadata, pipeline
clipengine/radar/       models, filters, fetch (HTTP/browser + block detection), adapters/, monitor, notify
clipengine/server.py    FastAPI app + SSE + static UI
clipengine/db.py        SQLite (campaigns, adapter status, presets, clips)
frontend/               React + Vite UI (Studio, Radar, Library, Settings)
clipengine/engine/layout.py     scene cuts and speaker / split / facecam / follow / screen framing
clipengine/engine/captionbox.py caption geometry and safe zones
config/viral_playbook.json      tunable layout, caption and scoring settings
scripts/                bootstrap.py, make_test_video.py, prep_qa.py
tests/                  pytest suite
docs/                   research notes and QA reports
```

## License

MIT, as upstream.
