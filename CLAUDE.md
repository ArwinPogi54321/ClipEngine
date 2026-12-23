# ClipEngine: working rules

Local-first clipping engine with a campaign radar.
- **Backend:** FastAPI app in `clipengine/`, run with `main.py serve`.
- **Frontend:** React/Vite in `frontend/`.
- **Python:** use the venv, `.venv\Scripts\python`. Its base interpreter is the Python 3.11 in `%LOCALAPPDATA%\spyder-6`.

## MANDATORY visual QA rule

Never declare clipping, framing, subtitle or highlight work complete until every rendered test clip passes visual QA:

1. Prepare the QA package. It creates `<clip>_qa/` with 8 ruler-annotated frames, `qa_sheet.png` and `qa_meta.json`:
   ```
   python scripts/prep_qa.py "<path\to\clip.mp4>"
   ```
2. Dispatch a **fresh, separate-context** audit with the `clip-qa-supervisor` agent (`.claude/agents/clip-qa-supervisor.md`) on that `_qa` folder.
   - If the named agent is not registered in the current session (agents load at session start), spawn a fresh general-purpose subagent instead. Pass it the full contents of `.claude/agents/clip-qa-supervisor.md` as its instructions, plus the `_qa` folder path.
3. If the verdict is `VERDICT: FAIL`, fix the root cause in the pipeline, re-render, re-run `prep_qa.py` and re-audit with a fresh agent.
4. Repeat until every test clip gets `VERDICT: PASS`: score ≥ 75 and zero hard fails.

The supervisor's hard fails:
- a caption touching any face;
- text below the 78% line or in the right 14% rail;
- the speaker cropped out or lost;
- more than 4 words per caption flash, misspellings or bad sync;
- a mid-sentence start, missing payoff, dead air, or a mid moment.

## Other checks before finishing
- `.venv\Scripts\python -m pytest -q`: all tests, including the Campaign Radar tests, must pass. The live probe hits real sites.
- `cd frontend && npm run build`: zero TypeScript or bundle errors.
- Never use headless browsers to get past bot walls (Cloudflare, Vercel checkpoint, CAPTCHAs). Report the adapter as `blocked` and use manual import.

## Where things live
- Clip selection and the virality rubric: `clipengine/engine/highlights.py`, `clipengine/engine/prosody.py`, `config/viral_playbook.json`.
- Framing:
  - `clipengine/engine/layout.py` handles scene cuts and PiP / speaker / multi / screen classification.
  - `clipengine/engine/framing.py` has the YuNet face detector and tracking.
- Captions:
  - `clipengine/engine/subtitles.py` handles chunking and face-aware placement.
  - `clipengine/engine/captionbox.py` does pixel geometry and the safe-zone math.
- Render plus the verification guard: `clipengine/engine/render.py`.
- Research notes: `docs/viral_streamer_playbook.md`.
