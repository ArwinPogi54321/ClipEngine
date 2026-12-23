import { useCallback, useEffect, useRef, useState } from "react";
import { api, copyText, fmtTime, Job, Preset, Project, ProjectSummary, Tier, tierOf } from "../api";
import { on } from "../events";
import type { ToastFn } from "../App";
import { CAPTION_STYLES, ClipEdit, FacecamDrawer, QuickFixEditor, SafeZones, ScoreBars, TierBadge, ViralityChart } from "./QuickFix";

interface Style {
  layout: string;
  fps: number;
  font: string;
  font_size: number;
  primary_color: string;
  highlight_color: string;
  outline_color: string;
  uppercase: boolean;
  max_words: number;
  subtitles: boolean;
  hook_banner: boolean;
  trim_silence: boolean;
  loudnorm: boolean;
}

const DEFAULT_STYLE: Style = {
  layout: "auto",
  fps: 30,
  font: "Arial Black",
  font_size: 80,
  primary_color: "#FFFFFF",
  highlight_color: "#FFE135",
  outline_color: "#000000",
  uppercase: true,
  max_words: 3,
  subtitles: true,
  hook_banner: true,
  trim_silence: true,
  loudnorm: true,
};

const LAYOUTS = [
  { id: "auto", label: "Auto (scene-aware)" },
  { id: "pip", label: "PiP Split-Screen" },
  { id: "speaker", label: "Speaker Crop" },
  { id: "multi", label: "Multi-Speaker Split" },
  { id: "group", label: "Follow Cam (tracks the streamer)" },
  { id: "screen", label: "Blurred Fit" },
];
const LEGACY_LAYOUT: Record<string, string> = {
  "auto-speaker-crop": "auto", "split-screen": "multi", "blurred-bg-fit": "screen", "pip-split": "pip", "speaker-crop": "speaker",
};
type TabId = "all" | Tier;

function useJob(jobId: string | null, onDone?: (j: Job) => void) {
  const [job, setJob] = useState<Job | null>(null);
  const doneRef = useRef(onDone);
  doneRef.current = onDone;
  useEffect(() => {
    if (!jobId) {
      setJob(null);
      return;
    }
    let finished = false;
    const handle = (j: Job) => {
      if (j.id !== jobId) return;
      setJob((prev) => ({ ...(prev ?? j), ...j }));
      if (!finished && ["done", "error", "cancelled"].includes(j.status)) {
        finished = true;
        if (j.status === "done" && j.result === undefined) {
          api.get<Job>(`/api/jobs/${jobId}`).then((full) => {
            setJob(full);
            doneRef.current?.(full);
          });
        } else doneRef.current?.(j);
      }
    };
    const offs = [on("job.progress", handle), on("job.finished", handle)];
    // Poll as a safety net in case an SSE event was missed.
    const t = setInterval(() => {
      if (!finished) api.get<Job>(`/api/jobs/${jobId}`).then(handle).catch(() => undefined);
    }, 2500);
    api.get<Job>(`/api/jobs/${jobId}`).then(handle).catch(() => undefined);
    return () => {
      offs.forEach((o) => o());
      clearInterval(t);
    };
  }, [jobId]);
  return job;
}

function Progress({ job }: { job: Job | null }) {
  if (!job) return null;
  return (
    <div className="progress-wrap">
      <div className="progress">
        <div className={`bar ${job.status}`} style={{ width: `${Math.round(job.progress * 100)}%` }} />
      </div>
      <div className="progress-label">
        {job.status === "error" ? <span className="err">{job.error}</span> : job.message} · {Math.round(job.progress * 100)}%
      </div>
    </div>
  );
}

function RenderResult({ jobId, toast }: { jobId: string; toast: ToastFn }) {
  const job = useJob(jobId);
  const [zones, setZones] = useState(false);
  if (!job) return null;
  const r = job.result;
  return (
    <div className="render-result card" data-testid="render-result">
      <div className="row between">
        <strong className="ellipsis">{job.title}</strong>
        {job.status === "running" || job.status === "queued" ? (
          <button className="btn small ghost" onClick={() => api.post(`/api/jobs/${job.id}/cancel`)}>Cancel</button>
        ) : null}
      </div>
      {job.status !== "done" ? <Progress job={job} /> : null}
      {job.status === "done" && r ? (
        <div className="result-body">
          <div className="vp-wrap">
            <video src={r.url} controls preload="metadata" className="vertical-preview" />
            {zones && <SafeZones />}
          </div>
          <div className="meta-card">
            <div className="kv"><span>Hook</span><b>{r.metadata.hook_title}</b></div>
            <div className="kv"><span>Viral score</span><b>{r.metadata.viral_score}</b></div>
            {r.metadata.guard_ok !== undefined && (
              <div className="kv"><span>Render guard</span>
                <b className={r.metadata.guard_ok ? "ok-text" : "warn"}>{r.metadata.guard_ok ? "PASS" : "CHECK"} · face visible {Math.round(100 * (r.metadata.face_visible_ratio ?? 0))}%</b>
              </div>
            )}
            <label className="check small"><input type="checkbox" checked={zones} onChange={(e) => setZones(e.target.checked)} /> Safe-zone overlay</label>
            <div className="kv"><span>Output</span><b>{r.probe.width}×{r.probe.height} · {r.probe.duration.toFixed(1)}s · {r.metadata.encoder}</b></div>
            <div className="kv"><span>Dead air cut</span><b>{r.metadata.dead_air_removed_s}s</b></div>
            <p className="muted small">{r.metadata.reason}</p>
            <textarea readOnly value={r.metadata.caption} rows={4} />
            <div className="row gap">
              <button className="btn small" onClick={() => copyText(r.metadata.caption).then(() => toast("Caption copied", "success"))}>Copy caption</button>
              <button className="btn small ghost" onClick={() => copyText(r.metadata.hashtags.join(" ")).then(() => toast("Hashtags copied", "success"))}>Copy hashtags</button>
              <button className="btn small ghost" onClick={() => api.post(`/api/clips/${r.clip_id}/open-folder`)}>Open folder</button>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}

export default function Studio({ params, toast }: { params: URLSearchParams; toast: ToastFn }) {
  const [source, setSource] = useState("");
  const [uploading, setUploading] = useState(false);
  const [numClips, setNumClips] = useState(3);
  const [provider, setProvider] = useState("");
  const [minS, setMinS] = useState(15);
  const [maxS, setMaxS] = useState(58);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [presetId, setPresetId] = useState(params.get("preset") || "");
  const [analyzeJobId, setAnalyzeJobId] = useState<string | null>(null);
  const [project, setProject] = useState<Project | null>(null);
  const [clips, setClips] = useState<ClipEdit[]>([]);
  const [style, setStyle] = useState<Style>(DEFAULT_STYLE);
  const [renderJobs, setRenderJobs] = useState<string[]>([]);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [tab, setTab] = useState<TabId>("all");
  const [showSkipped, setShowSkipped] = useState(false);
  const [editing, setEditing] = useState<string | null>(null);
  const [capStyle, setCapStyle] = useState("pop");
  const [drawCam, setDrawCam] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  const stopAt = useRef<number | null>(null);

  const preset = presets.find((p) => p.id === presetId) || null;

  const loadProjects = useCallback(() => api.get<ProjectSummary[]>("/api/projects").then(setProjects).catch(() => undefined), []);

  useEffect(() => {
    api.get<Preset[]>("/api/presets").then(setPresets).catch(() => undefined);
    loadProjects();
    const pid = params.get("project");
    if (pid) openProject(pid);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const p = params.get("preset");
    if (p) {
      setPresetId(p);
      api.get<Preset[]>("/api/presets").then(setPresets).catch(() => undefined);
    }
  }, [params]);

  useEffect(() => {
    if (preset?.layout) setStyle((s) => ({ ...s, layout: LEGACY_LAYOUT[preset.layout as string] ?? (preset.layout as string) }));
  }, [preset]);

  const setProjectData = (p: Project) => {
    setProject(p);
    const sorted = [...p.highlights].sort((a, b) => (b.score || 0) - (a.score || 0));
    const anySel = sorted.some((h) => h.selected !== undefined);
    setClips(sorted.map((h, i) => ({ ...h, hook_text: h.hook_title || h.title, selected: anySel ? !!h.selected : i < 3, caption_pct: "auto" })));
    setEditing(null);
  };

  const openProject = (id: string) =>
    api.get<Project>(`/api/projects/${id}`).then(setProjectData).catch((e) => toast(String(e.message), "error"));

  const analyzeJob = useJob(analyzeJobId, (j) => {
    if (j.status === "done" && j.result) {
      setProjectData(j.result as Project);
      loadProjects();
      if ((j.result as Project).provider_error) toast(`LLM fell back to heuristic: ${(j.result as Project).provider_error}`, "info");
    }
  });

  const upload = async (f: File) => {
    setUploading(true);
    try {
      const fd = new FormData();
      fd.append("file", f);
      const r = await api.post<{ path: string }>("/api/studio/upload", fd);
      setSource(r.path);
      toast(`Uploaded ${f.name}`, "success");
    } catch (e: any) {
      toast(`Upload failed: ${e.message}`, "error");
    } finally {
      setUploading(false);
    }
  };

  const analyze = async () => {
    if (!source.trim()) return toast("Paste a YouTube URL, video link or local path first", "error");
    try {
      const r = await api.post<{ job_id: string }>("/api/studio/analyze", {
        source: source.trim(), num_clips: numClips, provider: provider || undefined, min_s: minS, max_s: maxS,
        preset_id: presetId || undefined,
      });
      setProject(null);
      setClips([]);
      setAnalyzeJobId(r.job_id);
    } catch (e: any) {
      toast(e.message, "error");
    }
  };

  const updateClip = (id: string, patch: Partial<ClipEdit>) =>
    setClips((cs) => cs.map((c) => (c.id === id ? { ...c, ...patch } : c)));

  const playRange = (a: number, b: number) => {
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = Math.max(0, a);
    stopAt.current = b;
    v.play().catch(() => undefined);
  };
  const previewClip = (c: ClipEdit) => playRange(c.start_time, c.end_time);

  const addManualClip = () => {
    const v = videoRef.current;
    const t = v ? v.currentTime : 0;
    const id = `m${Date.now()}`;
    setClips((cs) => [
      ...cs,
      { id, title: "Manual clip", hook_text: "", start_time: +t.toFixed(2), end_time: +Math.min((project?.duration ?? t + 30), t + 30).toFixed(2), score: 0, selected: true, virality_reason: "Manually selected", tier: "quick_fix", caption_pct: "auto" },
    ]);
    setEditing(id);
    setTab("all");
  };

  const render = async (only?: ClipEdit) => {
    if (!project) return;
    const chosen = only ? [only] : clips.filter((c) => c.selected);
    if (!chosen.length) return toast("Select at least one clip", "error");
    if (chosen.some((c) => c.end_time - c.start_time > 60)) toast("A clip is over 60s; Shorts/Reels may cut it off", "info");
    try {
      const r = await api.post<{ job_ids: string[] }>("/api/studio/render", {
        project_id: project.id,
        preset_id: presetId || undefined,
        layout: style.layout,
        clips: chosen.map((c) => ({
          start_time: c.start_time, end_time: c.end_time, title: c.title, hook_text: c.hook_text,
          score: c.score, virality_reason: c.why || c.virality_reason, layout: c.layout || undefined, virality: c.virality,
          words: c.words?.length ? c.words : undefined, scene_overrides: c.scene_overrides || undefined,
          cuts: c.cuts?.length ? c.cuts : undefined,
          subtitles: { position_pct: c.caption_pct ?? "auto" },
        })),
        subtitles: {
          enabled: style.subtitles, font: style.font, font_size: style.font_size, primary_color: style.primary_color,
          highlight_color: style.highlight_color, outline_color: style.outline_color, uppercase: style.uppercase,
          position_pct: "auto", max_words: style.max_words,
        },
        render: { fps: style.fps, hook_banner: style.hook_banner, trim_silence: style.trim_silence, loudnorm: style.loudnorm },
      });
      setRenderJobs((j) => [...r.job_ids, ...j]);
      toast(`Queued ${r.job_ids.length} render${r.job_ids.length > 1 ? "s" : ""}`, "success");
    } catch (e: any) {
      toast(e.message, "error");
    }
  };

  const busy = analyzeJob && (analyzeJob.status === "running" || analyzeJob.status === "queued");
  const counts: Record<TabId, number> = {
    all: clips.filter((c) => showSkipped || tierOf(c) !== "skip").length,
    ready: clips.filter((c) => tierOf(c) === "ready").length,
    quick_fix: clips.filter((c) => tierOf(c) === "quick_fix").length,
    skip: clips.filter((c) => tierOf(c) === "skip").length,
  };
  const visible = clips
    .filter((c) => (tab === "all" ? showSkipped || tierOf(c) !== "skip" : tierOf(c) === tab))
    .sort((a, b) => (b.score || 0) - (a.score || 0));
  const hiddenSkips = showSkipped ? 0 : counts.skip;
  const editClip = clips.find((c) => c.id === editing) || null;

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>Clipping Studio</h1>
          <p className="muted">Paste a YouTube URL or upload a file → review AI highlights → render 1080×1920 shorts.</p>
        </div>
        {projects.length > 0 && (
          <select className="select" value="" onChange={(e) => e.target.value && openProject(e.target.value)} data-testid="recent-projects">
            <option value="">Open recent project…</option>
            {projects.map((p) => (
              <option key={p.id} value={p.id}>{p.title} · {p.highlight_count} highlights</option>
            ))}
          </select>
        )}
      </header>

      {preset && (
        <div className="card campaign-banner" data-testid="campaign-banner">
          <div className="row between">
            <div>
              <div className="eyebrow">Clipping for campaign preset</div>
              <strong>{preset.name}</strong>
              {preset.cpm != null && <span className="pill green">${preset.cpm}/1K views</span>}
              {preset.disclosure?.enabled && <span className="pill amber">Paid partnership disclosure</span>}
              {preset.watermark?.path ? <span className="pill">Watermark ✓</span> : <span className="pill muted-pill">No watermark uploaded</span>}
            </div>
            <div className="row gap">
              {preset.campaign_url && <a className="btn small ghost" href={preset.campaign_url} target="_blank" rel="noreferrer">Open brief ↗</a>}
              <a className="btn small ghost" href="#/settings">Edit preset</a>
              <button className="btn small ghost" onClick={() => setPresetId("")}>Clear</button>
            </div>
          </div>
          {(preset.required_hashtags?.length || preset.required_mentions?.length) ? (
            <div className="tags">
              {[...(preset.required_hashtags || []), ...(preset.required_mentions || [])].map((t) => <span key={t} className="tag">{t}</span>)}
            </div>
          ) : null}
          {preset.brief && <p className="brief">{preset.brief.slice(0, 600)}{preset.brief.length > 600 ? "…" : ""}</p>}
        </div>
      )}

      <section className="card">
        <div className="source-row">
          <input
            className="input grow"
            placeholder="https://youtube.com/watch?v=…  ·  direct .mp4 link  ·  C:\\videos\\podcast.mp4  ·  folder path"
            value={source}
            onChange={(e) => setSource(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && analyze()}
            data-testid="source-input"
          />
          <label className={`btn ghost ${uploading ? "disabled" : ""}`}>
            {uploading ? "Uploading…" : "Upload file"}
            <input type="file" accept="video/*" hidden onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])} />
          </label>
          <button className="btn primary" disabled={!!busy} onClick={analyze} data-testid="analyze-btn">
            {busy ? "Analyzing…" : "Find highlights"}
          </button>
        </div>
        <div className="options-row">
          <label>Clips <input className="input xs" type="number" min={1} max={20} value={numClips} onChange={(e) => setNumClips(+e.target.value)} /></label>
          <label>Min s <input className="input xs" type="number" min={5} value={minS} onChange={(e) => setMinS(+e.target.value)} /></label>
          <label>Max s <input className="input xs" type="number" min={10} value={maxS} onChange={(e) => setMaxS(+e.target.value)} /></label>
          <label>Highlight AI
            <select className="select" value={provider} onChange={(e) => setProvider(e.target.value)}>
              <option value="">Default (Settings)</option>
              <option value="ollama">Ollama (local, free)</option>
              <option value="openai">OpenAI</option>
              <option value="gemini">Gemini</option>
              <option value="heuristic">Heuristic (no LLM)</option>
            </select>
          </label>
          <label>Campaign preset
            <select className="select" value={presetId} onChange={(e) => setPresetId(e.target.value)} data-testid="preset-select">
              <option value="">None</option>
              {presets.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
            </select>
          </label>
        </div>
        <Progress job={analyzeJob} />
      </section>

      {project && (
        <div className="studio-grid">
          <section className="card player-card">
            <div className="row between">
              <h3 className="ellipsis">{project.title}</h3>
              <span className="muted small">{fmtTime(project.duration)} · {project.media.width}×{project.media.height} · {project.word_count} words · {project.provider}</span>
            </div>
            <video
              ref={videoRef}
              src={project.source_url}
              controls
              preload="metadata"
              className="source-player"
              onTimeUpdate={(e) => {
                const v = e.currentTarget;
                if (stopAt.current != null && v.currentTime >= stopAt.current) {
                  v.pause();
                  stopAt.current = null;
                }
              }}
            />
            <button className="btn small ghost" onClick={addManualClip}>+ Add clip at playhead</button>

            <h4>Style</h4>
            <div className="style-grid">
              <label>Layout
                <select className="select" value={style.layout} onChange={(e) => setStyle({ ...style, layout: e.target.value })} data-testid="layout-select">
                  {LAYOUTS.map((l) => <option key={l.id} value={l.id}>{l.label}</option>)}
                </select>
              </label>
              <label>FPS
                <select className="select" value={style.fps} onChange={(e) => setStyle({ ...style, fps: +e.target.value })}>
                  <option value={30}>30</option>
                  <option value={60}>60</option>
                </select>
              </label>
              <label>Font <input className="input" value={style.font} onChange={(e) => setStyle({ ...style, font: e.target.value })} /></label>
              <label>Size <input className="input" type="number" value={style.font_size} onChange={(e) => setStyle({ ...style, font_size: +e.target.value })} /></label>
              <label>Text <input type="color" value={style.primary_color} onChange={(e) => setStyle({ ...style, primary_color: e.target.value })} /></label>
              <label>Active word <input type="color" value={style.highlight_color} onChange={(e) => setStyle({ ...style, highlight_color: e.target.value })} /></label>
              <label>Stroke <input type="color" value={style.outline_color} onChange={(e) => setStyle({ ...style, outline_color: e.target.value })} /></label>
              <label>Words/flash <input className="input" type="number" min={2} max={4} value={style.max_words} onChange={(e) => setStyle({ ...style, max_words: Math.min(4, Math.max(2, +e.target.value)) })} /></label>
            </div>
            <div className="checks">
              {([
                ["subtitles", "Animated captions"], ["uppercase", "UPPERCASE"], ["hook_banner", "3s hook banner"],
                ["trim_silence", "Trim dead air"], ["loudnorm", "Loudness normalize"],
              ] as [keyof Style, string][]).map(([k, label]) => (
                <label key={k} className="check">
                  <input type="checkbox" checked={!!style[k]} onChange={(e) => setStyle({ ...style, [k]: e.target.checked })} /> {label}
                </label>
              ))}
            </div>
          </section>

          <section className="card highlights-card">
            <div className="row between">
              <h3>Clips ({visible.length}{hiddenSkips ? ` · ${hiddenSkips} skipped hidden` : ""})</h3>
              <div className="row gap">
                <button className="btn small ghost" onClick={() => setClips((cs) => cs.map((c) => ({ ...c, selected: !cs.every((x) => x.selected) })))}>Toggle all</button>
                <button className="btn primary" onClick={() => render()} data-testid="render-selected">Render selected ({clips.filter((c) => c.selected).length})</button>
              </div>
            </div>
            {project.provider_error && <p className="warn small">LLM unavailable → heuristic used. {project.provider_error}</p>}
            <div className="tabs" data-testid="triage-tabs">
              {(["all", "ready", "quick_fix", ...(showSkipped ? ["skip"] : [])] as TabId[]).map((t) => (
                <button key={t} className={`tab ${tab === t ? "on" : ""}`} onClick={() => setTab(t)} data-testid={`tab-${t}`}>
                  {t === "all" ? "All" : t === "ready" ? "Ready" : t === "quick_fix" ? "Quick Fix" : "Skip"} ({counts[t]})
                </button>
              ))}
              <label className="check small push"><input type="checkbox" checked={showSkipped} onChange={(e) => { setShowSkipped(e.target.checked); if (!e.target.checked && tab === "skip") setTab("all"); }} data-testid="show-skipped" /> Show Skipped</label>
            </div>
            <ViralityChart clips={visible} current={editing} onPick={(id) => setEditing(id)} />
            <div className="hl-list">
              {visible.map((c) => (
                <div key={c.id} className={`hl tier-${tierOf(c)} ${c.selected ? "sel" : ""} ${editing === c.id ? "editing" : ""}`} data-testid="highlight">
                  <div className="hl-top">
                    <input type="checkbox" checked={c.selected} onChange={(e) => updateClip(c.id, { selected: e.target.checked })} />
                    <TierBadge h={c} />
                    <input className="input title-input" value={c.title} onChange={(e) => updateClip(c.id, { title: e.target.value })} />
                  </div>
                  <div className="row gap wrap">
                    {(c.pillars || []).map((p) => <span key={p} className="tag pillar">{p.replace(/_/g, " ")}</span>)}
                    {(c.prosody_tags || []).map((p) => <span key={p} className="tag prosody">{p.replace(/_/g, " ").toLowerCase()}</span>)}
                    {c.duplicate_of && <span className="tag">backup of {c.duplicate_of}</span>}
                    <span className="muted small">{(c.end_time - c.start_time).toFixed(1)}s · {fmtTime(c.start_time)}–{fmtTime(c.end_time)}</span>
                  </div>
                  {c.virality && <ScoreBars h={c} />}
                  {(c.why || c.virality_reason) && <p className="small why"><b>Why:</b> {c.why || c.virality_reason}</p>}
                  {!!c.fixes?.length && <p className="small fixes"><b>Fix:</b> {c.fixes.join(" · ")}</p>}
                  {c.transcript && <p className="transcript">“{c.transcript.slice(0, 220)}{c.transcript.length > 220 ? "…" : ""}”</p>}
                  <label className="hook-label">Hook text (on-screen, first 3s)
                    <input className="input" value={c.hook_text ?? ""} onChange={(e) => updateClip(c.id, { hook_text: e.target.value })} />
                  </label>
                  <div className="row gap">
                    <select className="select small" value={c.layout || ""} onChange={(e) => updateClip(c.id, { layout: e.target.value || undefined })}>
                      <option value="">Framing: default</option>
                      {LAYOUTS.map((l) => <option key={l.id} value={l.id}>{l.label}</option>)}
                    </select>
                    <button className="btn small ghost" onClick={() => previewClip(c)}>▶ Preview</button>
                    <button className={`btn small ${editing === c.id ? "primary" : "ghost"}`} onClick={() => setEditing(editing === c.id ? null : c.id)} data-testid="edit-clip">{editing === c.id ? "Close editor" : "Quick-Fix"}</button>
                    <button className="btn small" onClick={() => render(c)}>Render</button>
                  </div>
                </div>
              ))}
              {!visible.length && <p className="muted small">No clips in this tab.</p>}
            </div>
          </section>
          {editClip && (
            <div className="qf-span">
              <QuickFixEditor
                project={project}
                clip={editClip}
                update={(patch) => updateClip(editClip.id, patch)}
                playRange={playRange}
                maxWords={style.max_words}
                captionStyle={capStyle}
                setCaptionStyle={(k) => {
                  setCapStyle(k);
                  const cs = CAPTION_STYLES[k];
                  setStyle((s) => ({ ...s, font: cs.font, primary_color: cs.primary_color, highlight_color: cs.highlight_color, outline_color: cs.outline_color }));
                }}
                onRender={() => render(editClip)}
                toast={toast}
                onDrawFacecam={() => setDrawCam(true)}
              />
            </div>
          )}
        </div>
      )}

      {drawCam && project && (
        <FacecamDrawer
          project={project}
          time={videoRef.current?.currentTime ?? (editClip?.start_time ?? 0)}
          onClose={() => setDrawCam(false)}
          onSaved={(box) => setProject({ ...project, facecam_box: box })}
          toast={toast}
        />
      )}

      {renderJobs.length > 0 && (
        <section>
          <h3>Renders</h3>
          <div className="render-grid">
            {renderJobs.map((id) => <RenderResult key={id} jobId={id} toast={toast} />)}
          </div>
        </section>
      )}
    </div>
  );
}
