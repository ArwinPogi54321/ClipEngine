import { useEffect, useMemo, useRef, useState } from "react";
import { api, fmtTime, Highlight, Project, RUBRIC, SceneInfo, Sentence, tierOf, Word } from "../api";
import type { ToastFn } from "../App";

export interface ClipEdit extends Highlight {
  selected: boolean;
  words?: Word[];                         // edited caption words (sent to the renderer)
  scene_overrides?: Record<string, string>;
  caption_pct?: number | "auto";
  cuts?: number[][];                      // source-second ranges removed from video + captions
}

export const FRAMING_MODES = [
  { id: "pip", label: "PiP Split-Screen" },
  { id: "speaker", label: "Speaker Crop" },
  { id: "multi", label: "Multi-Speaker Split" },
  { id: "group", label: "Follow Cam (tracks the streamer)" },
  { id: "screen", label: "Blurred Fit" },
];
export const modeLabel = (m: string) => FRAMING_MODES.find((x) => x.id === m)?.label ?? m;

export const CAPTION_STYLES: Record<string, { label: string; font: string; primary_color: string; highlight_color: string; outline_color: string }> = {
  pop: { label: "Bold Pop (white + yellow)", font: "Arial Black", primary_color: "#FFFFFF", highlight_color: "#FFE135", outline_color: "#000000" },
  green: { label: "Hype Green", font: "Arial Black", primary_color: "#FFFFFF", highlight_color: "#39FF14", outline_color: "#000000" },
  red: { label: "Red Alert", font: "Impact", primary_color: "#FFFFFF", highlight_color: "#FF3B3B", outline_color: "#000000" },
  clean: { label: "Clean (Segoe UI Black)", font: "Segoe UI Black", primary_color: "#FFFFFF", highlight_color: "#7DD3FC", outline_color: "#111111" },
};

const TIER_LABEL = { ready: "Ready", quick_fix: "Quick Fix", skip: "Skip" } as const;
const BAR_COLORS = ["#22c55e", "#60a5fa", "#f59e0b", "#c084fc", "#f472b6", "#2dd4bf"];

/* ------------------------------------------------------------------ score chart */

export function ScoreBars({ h }: { h: Highlight }) {
  const v = h.virality || {};
  return (
    <div className="score-bars" data-testid="score-bars">
      {RUBRIC.map((r, i) => {
        const val = Number(v[r.key] ?? 0);
        return (
          <div key={r.key} className="sb-row" title={h.justification?.[r.key] || ""}>
            <span className="sb-label">{r.label}</span>
            <span className="sb-track"><span className="sb-fill" style={{ width: `${(100 * val) / r.max}%`, background: BAR_COLORS[i] }} /></span>
            <span className="sb-val">{val}/{r.max}</span>
          </div>
        );
      })}
    </div>
  );
}

export function ViralityChart({ clips, onPick, current }: { clips: Highlight[]; onPick: (id: string) => void; current?: string | null }) {
  if (!clips.length) return null;
  return (
    <div className="v-chart" data-testid="virality-chart">
      <div className="v-legend">
        {RUBRIC.map((r, i) => <span key={r.key}><i style={{ background: BAR_COLORS[i] }} />{r.label}</span>)}
        <span className="v-mark">80 Ready · 60 Quick Fix</span>
      </div>
      {clips.map((c) => {
        const v = c.virality || {};
        return (
          <button key={c.id} className={`v-row ${current === c.id ? "cur" : ""}`} onClick={() => onPick(c.id)} title={c.title}>
            <span className="v-title ellipsis">{c.title}</span>
            <span className="v-stack">
              {RUBRIC.map((r, i) => <span key={r.key} style={{ width: `${Number(v[r.key] ?? 0)}%`, background: BAR_COLORS[i] }} />)}
              <span className="v-line" style={{ left: "60%" }} />
              <span className="v-line ready" style={{ left: "80%" }} />
            </span>
            <span className={`tier-badge ${tierOf(c)}`}>{c.score}</span>
          </button>
        );
      })}
    </div>
  );
}

export function TierBadge({ h }: { h: Highlight }) {
  const t = tierOf(h);
  return <span className={`tier-badge ${t}`} data-testid="tier-badge">{h.score} · {TIER_LABEL[t]}</span>;
}

/* ------------------------------------------------------------------ facecam box */

export function FacecamDrawer({ project, time, onClose, onSaved, toast }: {
  project: Project; time: number; onClose: () => void; onSaved: (box: number[] | null) => void; toast: ToastFn;
}) {
  // normalised corners [x0, y0, x1, y1] of the source frame (same format as the layout engine)
  const [box, setBox] = useState<number[] | null>(project.facecam_box ?? null);
  const [drag, setDrag] = useState<{ x: number; y: number } | null>(null);
  const ref = useRef<HTMLDivElement>(null);
  const auto = project.facecam_box_auto;
  const pt = (e: React.MouseEvent) => {
    const r = ref.current!.getBoundingClientRect();
    return { x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)) };
  };
  const save = async (b: number[] | null) => {
    try {
      const r = await api.put<{ facecam_box: number[] | null }>(`/api/projects/${project.id}/facecam`, { box: b });
      onSaved(r.facecam_box);
      toast(b ? "Facecam box saved for this VOD" : "Facecam box cleared (auto-detect)", "success");
      onClose();
    } catch (e: any) {
      toast(e.message, "error");
    }
  };
  const rect = (b: number[], cls: string) => (
    <div className={`cam-rect ${cls}`} style={{ left: `${b[0] * 100}%`, top: `${b[1] * 100}%`, width: `${(b[2] - b[0]) * 100}%`, height: `${(b[3] - b[1]) * 100}%` }} />
  );
  return (
    <div className="modal-bg" onClick={onClose}>
      <div className="modal card" onClick={(e) => e.stopPropagation()} data-testid="facecam-modal">
        <div className="row between">
          <strong>Draw the facecam box once for this VOD</strong>
          <button className="btn small ghost" onClick={onClose}>Close</button>
        </div>
        <p className="muted small">Drag a rectangle around the streamer's webcam overlay. PiP Split-Screen puts it in the top pane for every clip of this VOD. {auto ? "Dashed = auto-detected." : ""}</p>
        <div
          ref={ref}
          className="cam-canvas"
          onMouseDown={(e) => { const p = pt(e); setDrag(p); setBox([p.x, p.y, p.x, p.y]); }}
          onMouseMove={(e) => {
            if (!drag) return;
            const p = pt(e);
            setBox([Math.min(drag.x, p.x), Math.min(drag.y, p.y), Math.max(drag.x, p.x), Math.max(drag.y, p.y)]);
          }}
          onMouseUp={() => setDrag(null)}
        >
          <img src={`/api/projects/${project.id}/frame?t=${time.toFixed(2)}&w=960`} alt="source frame" draggable={false} />
          {auto && rect(auto, "auto")}
          {box && box[2] > box[0] && rect(box, "manual")}
        </div>
        <div className="row gap">
          <button className="btn primary small" disabled={!box || box[2] - box[0] < 0.02 || box[3] - box[1] < 0.02} onClick={() => save(box)}>Save box</button>
          <button className="btn small ghost" onClick={() => save(null)}>Clear (use auto-detect)</button>
          <span className="muted small">Frame at {fmtTime(time)}. Seek the player to a frame where the webcam is visible.</span>
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ quick-fix editor */

function chunkLines(words: Word[], maxWords: number): { start: number; end: number; idx: number[] }[] {
  const out: { start: number; end: number; idx: number[] }[] = [];
  let cur: number[] = [];
  words.forEach((w, i) => {
    if (!w.word.trim()) return;
    const prev = cur.length ? words[cur[cur.length - 1]] : null;
    if (cur.length && (cur.length >= maxWords || (prev && w.start - prev.end > 0.6))) {
      out.push({ start: words[cur[0]].start, end: words[cur[cur.length - 1]].end, idx: cur });
      cur = [];
    }
    cur.push(i);
    if (/[.!?]$/.test(w.word)) {
      out.push({ start: words[cur[0]].start, end: w.end, idx: cur });
      cur = [];
    }
  });
  if (cur.length) out.push({ start: words[cur[0]].start, end: words[cur[cur.length - 1]].end, idx: cur });
  return out;
}

export function QuickFixEditor({ project, clip, update, playRange, maxWords, captionStyle, setCaptionStyle, onRender, toast, onDrawFacecam }: {
  project: Project;
  clip: ClipEdit;
  update: (patch: Partial<ClipEdit>) => void;
  playRange: (a: number, b: number) => void;
  maxWords: number;
  captionStyle: string;
  setCaptionStyle: (k: string) => void;
  onRender: () => void;
  toast: ToastFn;
  onDrawFacecam: () => void;
}) {
  const [sentences, setSentences] = useState<Sentence[]>([]);
  const [words, setWords] = useState<Word[]>(clip.words ?? []);
  const [scenes, setScenes] = useState<SceneInfo[] | null>(null);
  const [detecting, setDetecting] = useState(false);
  const [safe, setSafe] = useState(true);
  const win = `${clip.start_time.toFixed(2)}-${clip.end_time.toFixed(2)}`;

  // words + sentence boundaries for the current window
  useEffect(() => {
    const t = setTimeout(() => {
      api.get<{ words: Word[]; sentences: Sentence[] }>(
        `/api/projects/${project.id}/words?start=${clip.start_time}&end=${clip.end_time}`,
      ).then((r) => {
        setSentences(r.sentences);
        const edited = new Map((clip.words ?? []).map((w) => [w.start.toFixed(3), w.word]));
        setWords(r.words.map((w) => (edited.has(w.start.toFixed(3)) ? { ...w, word: edited.get(w.start.toFixed(3))! } : w)));
      }).catch((e) => toast(e.message, "error"));
    }, 250);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project.id, win]);

  // trimming invalidates the per-scene plan
  useEffect(() => { setScenes(null); }, [win]);

  const lines = useMemo(() => chunkLines(words, maxWords), [words, maxWords]);
  const cuts = clip.cuts ?? [];
  const cutIndex = (l: { start: number; end: number }) => cuts.findIndex(([a, b]) => a <= l.start + 0.01 && b >= l.end - 0.01);
  const toggleCut = (li: number) => {
    const l = lines[li];
    const i = cutIndex(l);
    if (i >= 0) { update({ cuts: cuts.filter((_, k) => k !== i) }); return; }
    const nextStart = lines[li + 1]?.start ?? l.end + 0.3;   // take the pause after the line too
    const cut = [+(l.start - 0.04).toFixed(2), +Math.min(nextStart - 0.04, l.end + 0.3).toFixed(2)];
    update({ cuts: [...cuts, cut].sort((a, b) => a[0] - b[0]) });
  };
  const starts = sentences.filter((s) => s.start < clip.end_time - 2);
  const ends = sentences.filter((s) => s.end > clip.start_time + 2);
  const dur = clip.end_time - clip.start_time;

  const setTrim = (st: number, en: number) => {
    if (en - st < 3) return toast("Clip would be shorter than 3s", "error");
    if (en - st > 59.5) toast("Over 60s: Shorts/Reels/TikTok cut-offs; keep it under 58s", "info");
    update({ start_time: +st.toFixed(2), end_time: +en.toFixed(2), scene_overrides: {} });
  };

  const editLine = (li: number, text: string) => {
    const line = lines[li];
    const toks = text.trim().split(/\s+/).filter(Boolean);
    const next = words.slice();
    line.idx.forEach((wi, k) => {
      if (toks.length === line.idx.length) next[wi] = { ...next[wi], word: toks[k] };
      else next[wi] = { ...next[wi], word: k === 0 ? toks.join(" ") : "" };
    });
    setWords(next);
    update({ words: next.filter((w) => w.word.trim()) });
  };

  const detect = async () => {
    setDetecting(true);
    try {
      const r = await api.post<{ scenes: SceneInfo[] }>(`/api/projects/${project.id}/framing`, {
        start_time: clip.start_time, end_time: clip.end_time, scene_overrides: clip.scene_overrides || {},
      });
      setScenes(r.scenes);
    } catch (e: any) {
      toast(e.message, "error");
    } finally {
      setDetecting(false);
    }
  };

  const capPct = clip.caption_pct ?? "auto";
  const st = CAPTION_STYLES[captionStyle] || CAPTION_STYLES.pop;
  const sample = (lines[0]?.idx.map((i) => words[i].word).join(" ") || "CAPTION PREVIEW").toUpperCase();

  return (
    <div className="quickfix card" data-testid="quickfix">
      <div className="row between">
        <div>
          <div className="eyebrow">Quick-Fix Editor</div>
          <strong className="ellipsis">{clip.title}</strong> <TierBadge h={clip} />
        </div>
        <button className="btn primary small" onClick={onRender} data-testid="qf-render">Render this clip</button>
      </div>
      {!!clip.fixes?.length && (
        <ul className="fix-list">{clip.fixes.map((f, i) => <li key={i}>{f}</li>)}</ul>
      )}

      <h4>Trim (snapped to sentences)</h4>
      <div className="trim-row">
        <label>Start
          <select className="select" value={starts.find((s) => Math.abs(s.start - clip.start_time) < 0.25)?.start ?? ""} onChange={(e) => setTrim(+e.target.value - 0.1, clip.end_time)} data-testid="trim-start">
            <option value="">{fmtTime(clip.start_time)} (custom)</option>
            {starts.map((s) => <option key={s.start} value={s.start}>{fmtTime(s.start)} · {s.text.slice(0, 60)}</option>)}
          </select>
        </label>
        <label>End
          <select className="select" value={ends.find((s) => Math.abs(s.end + 0.25 - clip.end_time) < 0.3)?.end ?? ""} onChange={(e) => setTrim(clip.start_time, +e.target.value + 0.25)} data-testid="trim-end">
            <option value="">{fmtTime(clip.end_time)} (custom)</option>
            {ends.map((s) => <option key={s.end} value={s.end}>{fmtTime(s.end)} · …{s.text.slice(-60)}</option>)}
          </select>
        </label>
      </div>
      <div className="row gap wrap">
        <button className="btn tiny ghost" onClick={() => setTrim(clip.start_time - 0.5, clip.end_time)}>start −0.5s</button>
        <button className="btn tiny ghost" onClick={() => setTrim(clip.start_time + 0.5, clip.end_time)}>start +0.5s</button>
        <button className="btn tiny ghost" onClick={() => setTrim(clip.start_time, clip.end_time - 0.5)}>end −0.5s</button>
        <button className="btn tiny ghost" onClick={() => setTrim(clip.start_time, clip.end_time + 0.5)}>end +0.5s</button>
        <span className={`muted small ${dur > 58 ? "warn" : ""}`}>{dur.toFixed(1)}s</span>
      </div>
      <div className="row gap">
        <button className="btn small" onClick={() => playRange(clip.start_time, clip.start_time + 3)} data-testid="play-first">▶ Play First 3s</button>
        <button className="btn small" onClick={() => playRange(Math.max(clip.start_time, clip.end_time - 3), clip.end_time)} data-testid="play-last">▶ Play Last 3s</button>
        <button className="btn small ghost" onClick={() => playRange(clip.start_time, clip.end_time)}>▶ Whole clip</button>
      </div>

      <div className="qf-grid">
        <div>
          <h4>Captions ({lines.length} flashes, ≤{maxWords} words)</h4>
          <div className="muted small">
            ✂ cuts a line out of the video and the captions (a ramble, a repeat).
            {cuts.length > 0 && <> {cuts.length} cut{cuts.length > 1 ? "s" : ""} · <button className="btn tiny ghost" onClick={() => update({ cuts: [] })} data-testid="clear-cuts">restore all</button></>}
          </div>
          <div className="cap-table" data-testid="caption-table">
            {lines.map((l, li) => (
              <div key={`${l.start}-${li}`} className={`cap-row ${cutIndex(l) >= 0 ? "cut" : ""}`}>
                <button className="btn tiny ghost" title="Play this line" onClick={() => playRange(l.start - 0.1, l.end + 0.2)}>▶ {(l.start - clip.start_time).toFixed(1)}s</button>
                <input
                  className={`input ${l.idx.some((i) => (words[i].prob ?? 1) < 0.45) ? "lowconf" : ""}`}
                  defaultValue={l.idx.map((i) => words[i].word).join(" ")}
                  key={l.idx.map((i) => words[i].word).join(" ")}
                  onBlur={(e) => e.target.value !== l.idx.map((i) => words[i].word).join(" ") && editLine(li, e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
                />
                <button className="btn tiny ghost" title={cutIndex(l) >= 0 ? "Put this line back" : "Cut this line out of the clip"}
                  onClick={() => toggleCut(li)} data-testid="cut-line">{cutIndex(l) >= 0 ? "↺" : "✂"}</button>
              </div>
            ))}
            {!lines.length && <p className="muted small">No speech in this window.</p>}
          </div>
        </div>

        <div className="preview-col">
          <h4>Caption position &amp; style</h4>
          <label className="check"><input type="checkbox" checked={capPct === "auto"} onChange={(e) => update({ caption_pct: e.target.checked ? "auto" : 68 })} /> Auto (face-aware, per scene)</label>
          <input type="range" min={14} max={74} step={0.5} disabled={capPct === "auto"} value={capPct === "auto" ? 68 : capPct} onChange={(e) => update({ caption_pct: +e.target.value })} data-testid="caption-y" />
          <div className="muted small">{capPct === "auto" ? "Engine picks the face-free band" : `Caption centre at ${capPct}% (still moved off faces)`}</div>
          <select className="select" value={captionStyle} onChange={(e) => setCaptionStyle(e.target.value)} data-testid="caption-style">
            {Object.entries(CAPTION_STYLES).map(([k, s]) => <option key={k} value={k}>{s.label}</option>)}
          </select>
          <label className="check"><input type="checkbox" checked={safe} onChange={(e) => setSafe(e.target.checked)} /> Safe-zone overlay</label>
          <div className="phone" data-testid="phone-preview">
            <img src={`/api/projects/${project.id}/frame?t=${(clip.start_time + 1).toFixed(2)}&w=640`} alt="" />
            {safe && <SafeZones />}
            <div className="phone-cap" style={{ top: `${capPct === "auto" ? 68 : capPct}%`, fontFamily: st.font, color: st.primary_color, WebkitTextStroke: `1px ${st.outline_color}` }}>
              {sample.split(" ").map((w, i) => <span key={i} style={i === 1 ? { color: st.highlight_color } : undefined}>{w} </span>)}
            </div>
          </div>
        </div>
      </div>

      <h4>Framing, scene by scene</h4>
      <div className="row gap wrap">
        <button className="btn small" onClick={detect} disabled={detecting} data-testid="detect-scenes">{detecting ? "Detecting scenes…" : scenes ? "Re-detect scenes" : "Detect scenes"}</button>
        <button className="btn small ghost" onClick={onDrawFacecam} data-testid="draw-facecam">Draw Facecam Box (once per VOD)</button>
        {project.facecam_box ? <span className="pill green">Manual facecam box</span> : project.facecam_box_auto ? <span className="pill">Auto facecam detected</span> : null}
      </div>
      {scenes && (
        <div className="scene-list" data-testid="scene-list">
          {scenes.map((s) => {
            const ov = clip.scene_overrides?.[String(s.index)] || "";
            return (
              <div key={s.index} className="scene-row">
                <img src={`/api/projects/${project.id}/frame?t=${(s.t0 + Math.min(0.5, (s.t1 - s.t0) / 2)).toFixed(2)}&w=240`} alt="" onClick={() => playRange(s.t0, s.t1)} />
                <div className="grow">
                  <div className="small">Scene {s.index + 1} · {fmtTime(s.t0)}–{fmtTime(s.t1)} ({(s.t1 - s.t0).toFixed(1)}s)</div>
                  <div className="muted small">Auto: {modeLabel(s.auto_mode)} · {s.live_faces} live face(s)</div>
                </div>
                <select className="select small" value={ov} onChange={(e) => {
                  const next = { ...(clip.scene_overrides || {}) };
                  if (e.target.value) next[String(s.index)] = e.target.value; else delete next[String(s.index)];
                  update({ scene_overrides: next });
                }}>
                  <option value="">Auto ({modeLabel(s.auto_mode)})</option>
                  {FRAMING_MODES.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
                </select>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

export function SafeZones() {
  return (
    <div className="safe-zones" aria-hidden>
      <div className="sz top" />
      <div className="sz bottom"><span>78% TikTok/Reels UI</span></div>
      <div className="sz right" />
    </div>
  );
}
