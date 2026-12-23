import { useEffect, useState } from "react";
import { api, Preset, Settings as SettingsT } from "../api";
import type { ToastFn } from "../App";

function Health() {
  const [h, setH] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const run = (deep: boolean) => {
    setLoading(true);
    api.get(`/api/health?deep=${deep}`).then(setH).finally(() => setLoading(false));
  };
  useEffect(() => run(false), []);
  const Row = ({ label, ok, children }: { label: string; ok?: boolean; children?: React.ReactNode }) => (
    <div className="health-row"><span className={`dot ${ok ? "ok" : ok === false ? "bad" : "idle"}`} /><b>{label}</b><span className="muted small grow">{children}</span></div>
  );
  return (
    <section className="card" data-testid="health">
      <div className="row between">
        <h3>Dependency health</h3>
        <button className="btn small ghost" onClick={() => run(true)} disabled={loading}>{loading ? "Checking…" : "Deep check (load Whisper)"}</button>
      </div>
      {!h ? <div className="muted">Checking…</div> : (
        <div className="health">
          <Row label="FFmpeg" ok={h.ffmpeg.ok}>{h.ffmpeg.version} {h.ffmpeg.libass ? "· libass ✓" : "· libass ✗"} {h.ffmpeg.nvenc ? "· NVENC ✓" : ""}</Row>
          <Row label="FFprobe" ok={h.ffprobe.ok}>{h.ffprobe.path}</Row>
          <Row label="GPU / CUDA" ok={h.gpu.ok}>{h.gpu.name || "no CUDA device"} ({h.gpu.cuda_devices} device)</Row>
          <Row label="Whisper" ok={h.whisper.ok && h.whisper.loaded !== false}>
            model {h.whisper.model} · {h.whisper.device} · {h.whisper.compute_type}{h.whisper.loaded ? " · loaded ✓" : ""}{h.whisper.error ? ` · ${h.whisper.error}` : ""}
          </Row>
          <Row label="Face tracking" ok={h.face_tracking.ok}>{h.face_tracking.mediapipe && h.face_tracking.model ? "MediaPipe BlazeFace" : "OpenCV Haar fallback"}</Row>
          <Row label="yt-dlp" ok={h.yt_dlp.ok} />
          <Row label="Playwright" ok={h.playwright.ok}>headless browser fallback for JS-rendered sites</Row>
          <Row label="LLM" ok={h.llm.resolved !== "heuristic" ? true : undefined}>
            using <b>{h.llm.resolved}</b> (setting: {h.llm.configured}) · Ollama {h.llm.ollama.ok ? `up (${h.llm.ollama.models.length} models)` : "not running"}
          </Row>
        </div>
      )}
    </section>
  );
}

function PresetEditor({ p, onChange, onDelete, toast }: { p: Preset; onChange: (p: Preset) => void; onDelete: () => void; toast: ToastFn }) {
  const [d, setD] = useState<Preset>(p);
  useEffect(() => setD(p), [p]);
  const list = (v?: string[]) => (v || []).join(" ");
  const parse = (s: string) => s.split(/[\s,]+/).map((x) => x.trim()).filter(Boolean);
  const save = async () => {
    const r = await api.put<Preset>(`/api/presets/${p.id}`, d);
    onChange(r);
    toast("Preset saved", "success");
  };
  const uploadWm = async (f: File) => {
    const fd = new FormData();
    fd.append("file", f);
    try {
      const r = await api.post<Preset>(`/api/presets/${p.id}/watermark`, fd);
      onChange(r);
      toast("Watermark uploaded", "success");
    } catch (e: any) {
      toast(e.message, "error");
    }
  };
  return (
    <div className="preset card" data-testid="preset">
      <div className="row between gap">
        <input className="input grow" value={d.name} onChange={(e) => setD({ ...d, name: e.target.value })} />
        {d.campaign_url && <a className="btn small ghost" href={d.campaign_url} target="_blank" rel="noreferrer">Campaign ↗</a>}
        <a className="btn small ghost" href={`#/studio?preset=${p.id}`}>Use in Studio</a>
      </div>
      <div className="grid2">
        <label>Required hashtags<input className="input" value={list(d.required_hashtags)} onChange={(e) => setD({ ...d, required_hashtags: parse(e.target.value) })} placeholder="#brand #partner" /></label>
        <label>Required @mentions<input className="input" value={list(d.required_mentions)} onChange={(e) => setD({ ...d, required_mentions: parse(e.target.value) })} placeholder="@brand" /></label>
        <label>Extra hashtags<input className="input" value={list(d.extra_hashtags)} onChange={(e) => setD({ ...d, extra_hashtags: parse(e.target.value) })} /></label>
        <label>Call to action<input className="input" value={d.cta} onChange={(e) => setD({ ...d, cta: e.target.value })} /></label>
      </div>
      <div className="row gap wrap">
        <label className="check"><input type="checkbox" checked={d.disclosure.enabled} onChange={(e) => setD({ ...d, disclosure: { ...d.disclosure, enabled: e.target.checked } })} /> Paid-partnership disclosure</label>
        <input className="input" value={d.disclosure.text} onChange={(e) => setD({ ...d, disclosure: { ...d.disclosure, text: e.target.value } })} title="Overlay text" />
        <input className="input xs" value={d.disclosure.hashtag} onChange={(e) => setD({ ...d, disclosure: { ...d.disclosure, hashtag: e.target.value } })} title="Caption tag" />
        <label className="check"><input type="checkbox" checked={d.disclosure.overlay} onChange={(e) => setD({ ...d, disclosure: { ...d.disclosure, overlay: e.target.checked } })} /> on-screen tag</label>
      </div>
      <div className="row gap wrap wm-row">
        {d.watermark.path ? <img className="wm-thumb" src={`/api/presets/${p.id}/watermark?t=${encodeURIComponent(d.watermark.path)}`} alt="watermark" /> : <span className="muted small">No watermark</span>}
        <label className="btn small ghost">Upload logo PNG<input type="file" accept="image/png,image/webp,image/jpeg" hidden onChange={(e) => e.target.files?.[0] && uploadWm(e.target.files[0])} /></label>
        <select className="select" value={d.watermark.position} onChange={(e) => setD({ ...d, watermark: { ...d.watermark, position: e.target.value } })}>
          {["top-left", "top-right", "top-center", "bottom-left", "bottom-right", "center"].map((x) => <option key={x}>{x}</option>)}
        </select>
        <label>Opacity <input type="range" min={0.1} max={1} step={0.05} value={d.watermark.opacity} onChange={(e) => setD({ ...d, watermark: { ...d.watermark, opacity: +e.target.value } })} /></label>
        <label>Size <input type="range" min={0.08} max={0.5} step={0.01} value={d.watermark.scale} onChange={(e) => setD({ ...d, watermark: { ...d.watermark, scale: +e.target.value } })} /></label>
      </div>
      <label>Brief (fed to the highlight AI)<textarea className="input" rows={3} value={d.brief || ""} onChange={(e) => setD({ ...d, brief: e.target.value })} /></label>
      <div className="row gap">
        <button className="btn primary small" onClick={save}>Save preset</button>
        <button className="btn ghost small danger" onClick={onDelete}>Delete</button>
      </div>
    </div>
  );
}

const BROWSER_LABELS: Record<string, string> = {
  "": "Don't use a browser", firefox: "Firefox (works best)", chrome: "Chrome", edge: "Edge", brave: "Brave",
  opera: "Opera", vivaldi: "Vivaldi", chromium: "Chromium", safari: "Safari (Mac)", whale: "Whale",
};

function Downloads({ s, setS, toast }: { s: SettingsT; setS: (s: SettingsT) => void; toast: ToastFn }) {
  const [st, setSt] = useState<any>(null);
  const [url, setUrl] = useState("");
  const [check, setCheck] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const refresh = () => api.get<any>("/api/download/sign-in").then(setSt).catch(() => undefined);
  useEffect(() => { refresh(); }, []);
  const resync = async () => setS(await api.get<SettingsT>("/api/settings"));
  const setBrowser = async (b: string) => {
    setS(await api.put<SettingsT>("/api/settings", { download: { cookies_from_browser: b } }));
    setCheck(null);
    refresh();
  };
  const upload = async (f: File) => {
    const fd = new FormData();
    fd.append("file", f);
    try {
      const r = await api.post<any>("/api/download/cookies", fd);
      setSt(r);
      setCheck(null);
      await resync();
      toast(r.signed_in ? "cookies.txt loaded: signed-in YouTube session found" : "cookies.txt loaded, but no YouTube login was found in it", r.signed_in ? "success" : "info");
    } catch (e: any) {
      toast(e.message, "error");
    }
  };
  const remove = async () => {
    setSt(await api.del<any>("/api/download/cookies"));
    setCheck(null);
    await resync();
    toast("cookies.txt removed", "success");
  };
  const runCheck = async () => {
    if (!url.trim()) return toast("Paste a YouTube link to check", "error");
    setBusy(true);
    setCheck(null);
    try {
      setCheck(await api.post<any>("/api/download/check", { url: url.trim() }));
    } catch (e: any) {
      toast(e.message, "error");
    } finally {
      setBusy(false);
    }
  };
  const browser = s.download?.cookies_from_browser || "";
  const hasFile = !!st?.cookies_file;
  return (
    <section className="card" data-testid="downloads">
      <div className="row between"><h3>Downloads: YouTube sign-in</h3><span className="muted small">Signed in via: <b data-testid="sign-in-method">{st?.method ?? "…"}</b></span></div>
      <p className="muted small">Age-restricted, members-only and private videos only download for a signed-in account. Your cookies stay on this PC and are only sent to YouTube. If both are set, the cookies.txt file is used.</p>
      <div className="grid3">
        <div className="field">
          <span className="muted small">cookies.txt (most reliable on Windows)</span>
          <div className="row gap">
            <label className="btn small ghost">{hasFile ? "Replace…" : "Upload cookies.txt…"}<input type="file" accept=".txt,text/plain" hidden data-testid="cookies-upload" onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) upload(f); }} /></label>
            {hasFile && <button className="btn small ghost danger" onClick={remove}>Remove</button>}
          </div>
          <span className="small">{hasFile ? (st.signed_in ? <span className="ok-text">✓ {st.cookies} cookies, signed in to YouTube</span> : <span className="warn">{st.cookies} cookies, but no YouTube login in them</span>) : <span className="muted">None loaded</span>}</span>
        </div>
        <label>Or use the login from this browser
          <select className="select" value={browser} onChange={(e) => setBrowser(e.target.value)} data-testid="cookie-browser">
            {(st?.browsers ? ["", ...st.browsers] : Object.keys(BROWSER_LABELS)).map((b: string) => <option key={b} value={b}>{BROWSER_LABELS[b] || b}</option>)}
          </select>
          <span className="small muted">Recent Chrome/Edge on Windows lock their cookies; Firefox works. Close the browser first.</span>
        </label>
        <div className="field">
          <span className="muted small">Check a video without downloading it</span>
          <div className="row gap">
            <input className="input grow" value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://www.youtube.com/watch?v=…" data-testid="check-url" onKeyDown={(e) => e.key === "Enter" && runCheck()} />
            <button className="btn small" onClick={runCheck} disabled={busy} data-testid="check-access">{busy ? "Checking…" : "Check access"}</button>
          </div>
          {check && (check.ok
            ? <span className="small ok-text" data-testid="check-result">✓ Can download: {check.title}{check.age_limit ? ` (age ${check.age_limit}+)` : ""}</span>
            : <span className="small err" data-testid="check-result">✗ {check.error}</span>)}
        </div>
      </div>
      <details className="small muted help">
        <summary>How to make a cookies.txt</summary>
        <ol>
          <li>In Chrome or Edge, install a cookies.txt exporter such as “Get cookies.txt LOCALLY” (the one yt-dlp's docs suggest).</li>
          <li>Open a private/InPrivate window (allow the extension there), sign in to YouTube, and open any video.</li>
          <li>Click the extension and export cookies for youtube.com, then close that private window so YouTube doesn't rotate them.</li>
          <li>Upload the file here and use “Check access” on the video that failed. Re-export if it stops working weeks later.</li>
        </ol>
      </details>
    </section>
  );
}

export default function Settings({ toast, onSaved }: { toast: ToastFn; onSaved: (s: SettingsT) => void }) {
  const [s, setS] = useState<SettingsT | null>(null);
  const [presets, setPresets] = useState<Preset[]>([]);

  useEffect(() => {
    api.get<SettingsT>("/api/settings").then(setS);
    api.get<Preset[]>("/api/presets").then(setPresets);
  }, []);

  if (!s) return <div className="view"><div className="muted">Loading…</div></div>;

  const set = (section: string, key: string, value: any) => setS({ ...s, [section]: { ...s[section], [key]: value } });
  const save = async () => {
    const r = await api.put<SettingsT>("/api/settings", s);
    setS(r);
    onSaved(r);
    toast("Settings saved", "success");
  };
  const testPing = async () => {
    await api.put("/api/settings", { notifications: s.notifications });
    const r = await api.post<{ results: Record<string, string> }>("/api/notify/test");
    const parts = Object.entries(r.results).map(([k, v]) => `${k}: ${v}`);
    toast(`Test ping → UI ✓ ${parts.join(" · ")}`, "success");
  };
  const newPreset = async () => {
    const p = await api.post<Preset>("/api/presets", { name: "New campaign preset" });
    setPresets([p, ...presets]);
  };

  const L = s.llm, W = s.whisper, R = s.render, RA = s.radar, N = s.notifications;

  return (
    <div className="view">
      <header className="view-head">
        <div><h1>Settings</h1><p className="muted">Stored locally in data/settings.json. API keys never leave this machine except to their own provider.</p></div>
        <button className="btn primary" onClick={save} data-testid="save-settings">Save settings</button>
      </header>

      <Health />

      <section className="card">
        <h3>Highlight AI</h3>
        <div className="grid3">
          <label>Provider
            <select className="select" value={L.provider} onChange={(e) => set("llm", "provider", e.target.value)} data-testid="llm-provider">
              <option value="auto">Auto (Ollama → OpenAI → Gemini → heuristic)</option>
              <option value="ollama">Ollama (free, local)</option>
              <option value="openai">OpenAI</option>
              <option value="gemini">Google Gemini</option>
              <option value="heuristic">Heuristic only (no LLM)</option>
            </select>
          </label>
          <label>Ollama URL<input className="input" value={L.ollama_url} onChange={(e) => set("llm", "ollama_url", e.target.value)} /></label>
          <label>Ollama model<input className="input" value={L.ollama_model} onChange={(e) => set("llm", "ollama_model", e.target.value)} /></label>
          <label>OpenAI API key<input className="input" type="password" value={L.openai_api_key} onChange={(e) => set("llm", "openai_api_key", e.target.value)} placeholder="sk-…" /></label>
          <label>OpenAI model<input className="input" value={L.openai_model} onChange={(e) => set("llm", "openai_model", e.target.value)} /></label>
          <label>OpenAI base URL (optional)<input className="input" value={L.openai_base_url} onChange={(e) => set("llm", "openai_base_url", e.target.value)} /></label>
          <label>Gemini API key<input className="input" type="password" value={L.gemini_api_key} onChange={(e) => set("llm", "gemini_api_key", e.target.value)} /></label>
          <label>Gemini model<input className="input" value={L.gemini_model} onChange={(e) => set("llm", "gemini_model", e.target.value)} /></label>
        </div>
      </section>

      <section className="card">
        <h3>Transcription & rendering</h3>
        <div className="grid3">
          <label>Whisper model
            <select className="select" value={W.model} onChange={(e) => set("whisper", "model", e.target.value)}>
              {["auto", "tiny", "base", "small", "medium", "large-v3", "distil-large-v3"].map((m) => <option key={m}>{m}</option>)}
            </select>
          </label>
          <label>Device
            <select className="select" value={W.device} onChange={(e) => set("whisper", "device", e.target.value)}>
              {["auto", "cuda", "cpu"].map((m) => <option key={m}>{m}</option>)}
            </select>
          </label>
          <label>Compute type
            <select className="select" value={W.compute_type} onChange={(e) => set("whisper", "compute_type", e.target.value)}>
              {["auto", "int8", "int8_float16", "float16", "float32"].map((m) => <option key={m}>{m}</option>)}
            </select>
          </label>
          <label>Language (blank = auto)<input className="input" value={W.language} onChange={(e) => set("whisper", "language", e.target.value)} placeholder="en" /></label>
          <label>Video encoder
            <select className="select" value={R.encoder} onChange={(e) => set("render", "encoder", e.target.value)}>
              <option value="auto">Auto (NVENC if available)</option><option value="libx264">libx264 (CPU)</option><option value="h264_nvenc">NVIDIA NVENC</option>
            </select>
          </label>
          <label>Quality (CRF/CQ, lower = better)<input className="input" type="number" min={14} max={30} value={R.crf} onChange={(e) => set("render", "crf", +e.target.value)} /></label>
          <label>Target loudness (LUFS)<input className="input" type="number" step={0.5} value={R.target_lufs} onChange={(e) => set("render", "target_lufs", +e.target.value)} /></label>
          <label>Max pause kept (s)<input className="input" type="number" step={0.1} value={R.max_silence_s} onChange={(e) => set("render", "max_silence_s", +e.target.value)} /></label>
        </div>
      </section>

      <Downloads s={s} setS={setS} toast={toast} />

      <section className="card">
        <h3>Campaign radar</h3>
        <div className="grid3">
          <label className="check"><input type="checkbox" checked={RA.enabled} onChange={(e) => set("radar", "enabled", e.target.checked)} /> Background polling enabled</label>
          <label>Poll every (minutes)<input className="input" type="number" min={1} value={RA.poll_interval_min} onChange={(e) => set("radar", "poll_interval_min", +e.target.value)} data-testid="poll-interval" /></label>
          <label className="check"><input type="checkbox" checked={RA.use_browser_fallback} onChange={(e) => set("radar", "use_browser_fallback", e.target.checked)} /> Headless browser for JS-rendered pages</label>
          <label className="check"><input type="checkbox" checked={RA.enrich_details} onChange={(e) => set("radar", "enrich_details", e.target.checked)} /> Fetch campaign detail pages</label>
          <label className="check"><input type="checkbox" checked={RA.baseline_silent} onChange={(e) => set("radar", "baseline_silent", e.target.checked)} /> Don't ping for campaigns found on a source's first poll</label>
        </div>
      </section>

      <section className="card">
        <div className="row between"><h3>Pings & alerts</h3><button className="btn small" onClick={testPing} data-testid="test-ping">Send test ping</button></div>
        <div className="grid3">
          <label className="check"><input type="checkbox" checked={N.ui_sound} onChange={(e) => set("notifications", "ui_sound", e.target.checked)} /> Sound in web UI</label>
          <label className="check"><input type="checkbox" checked={N.desktop} onChange={(e) => set("notifications", "desktop", e.target.checked)} /> Native desktop notification</label>
          <span />
          <label className="check"><input type="checkbox" checked={N.discord_enabled} onChange={(e) => set("notifications", "discord_enabled", e.target.checked)} /> Discord webhook</label>
          <label className="span2">Discord webhook URL<input className="input" type="password" value={N.discord_webhook_url} onChange={(e) => set("notifications", "discord_webhook_url", e.target.value)} placeholder="https://discord.com/api/webhooks/…" /></label>
          <label className="check"><input type="checkbox" checked={N.telegram_enabled} onChange={(e) => set("notifications", "telegram_enabled", e.target.checked)} /> Telegram bot</label>
          <label>Bot token<input className="input" type="password" value={N.telegram_bot_token} onChange={(e) => set("notifications", "telegram_bot_token", e.target.value)} /></label>
          <label>Chat ID<input className="input" value={N.telegram_chat_id} onChange={(e) => set("notifications", "telegram_chat_id", e.target.value)} /></label>
        </div>
      </section>

      <section>
        <div className="row between"><h3>Campaign presets</h3><button className="btn small" onClick={newPreset}>+ New preset</button></div>
        <p className="muted small">“Clip This” on a radar card creates one automatically with the campaign's rate, brief, hashtags and disclosure rules. Upload the brand's watermark here.</p>
        <div className="presets">
          {presets.length === 0 && <div className="empty small">No presets yet.</div>}
          {presets.map((p) => (
            <PresetEditor key={p.id} p={p} toast={toast}
              onChange={(np) => setPresets(presets.map((x) => (x.id === np.id ? np : x)))}
              onDelete={async () => { await api.del(`/api/presets/${p.id}`); setPresets(presets.filter((x) => x.id !== p.id)); }} />
          ))}
        </div>
      </section>
    </div>
  );
}
