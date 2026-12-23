import { useCallback, useEffect, useState } from "react";
import { api, ClipRecord, copyText, Job, timeAgo } from "../api";
import { on } from "../events";
import type { ToastFn } from "../App";

function JobRow({ job }: { job: Job }) {
  const [open, setOpen] = useState(false);
  const [detail, setDetail] = useState<Job | null>(null);
  useEffect(() => {
    if (!open) return;
    const load = () => api.get<Job>(`/api/jobs/${job.id}`).then(setDetail).catch(() => undefined);
    load();
    const off = on("job.log", (d) => d.id === job.id && load());
    return off;
  }, [open, job.id]);
  const active = job.status === "running" || job.status === "queued";
  return (
    <div className={`job ${job.status}`} data-testid="job-row">
      <div className="row between gap">
        <span className={`pill status-${job.status}`}>{job.status}</span>
        <span className="pill">{job.kind}</span>
        <span className="grow ellipsis">{job.title}</span>
        <span className="muted small">{job.message}</span>
        <span className="muted small">{timeAgo(job.created_at)}</span>
        {active && <button className="btn tiny ghost" onClick={() => api.post(`/api/jobs/${job.id}/cancel`)}>Cancel</button>}
        <button className="btn tiny ghost" onClick={() => setOpen(!open)}>{open ? "Hide logs" : "Logs"}</button>
      </div>
      <div className="progress thin"><div className={`bar ${job.status}`} style={{ width: `${Math.round(job.progress * 100)}%` }} /></div>
      {job.error && <div className="err small">{job.error}</div>}
      {open && <pre className="logs">{(detail?.logs || []).join("\n") || "No logs yet"}</pre>}
    </div>
  );
}

export default function Library({ toast }: { toast: ToastFn }) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [clips, setClips] = useState<ClipRecord[]>([]);

  const loadJobs = useCallback(() => api.get<Job[]>("/api/jobs").then(setJobs).catch(() => undefined), []);
  const loadClips = useCallback(() => api.get<ClipRecord[]>("/api/clips").then(setClips).catch(() => undefined), []);

  useEffect(() => {
    loadJobs();
    loadClips();
    const offs = [
      on("job.created", loadJobs),
      on("job.finished", loadJobs),
      on("job.progress", (j: Job) => setJobs((js) => (js.some((x) => x.id === j.id) ? js.map((x) => (x.id === j.id ? { ...x, ...j } : x)) : [j, ...js]))),
      on("clip.created", loadClips),
    ];
    return () => offs.forEach((o) => o());
  }, [loadJobs, loadClips]);

  const remove = async (c: ClipRecord) => {
    if (!confirm(`Remove "${c.metadata.hook_title}" from the library and delete its files?`)) return;
    await api.del(`/api/clips/${c.id}?delete_files=true`);
    loadClips();
  };

  const copy = (t: string, what: string) => copyText(t).then(() => toast(`${what} copied`, "success"));

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>Library & Queue</h1>
          <p className="muted">Render queue, logs and finished clips with ready-to-post metadata.</p>
        </div>
      </header>

      <section className="card">
        <h3>Queue ({jobs.filter((j) => j.status === "running" || j.status === "queued").length} active)</h3>
        <div className="jobs">
          {jobs.length === 0 && <div className="empty small">No jobs yet.</div>}
          {jobs.slice(0, 40).map((j) => <JobRow key={j.id} job={j} />)}
        </div>
      </section>

      <h3>Clips ({clips.length})</h3>
      <div className="clip-grid" data-testid="clip-grid">
        {clips.length === 0 && <div className="empty">Rendered clips appear here.</div>}
        {clips.map((c) => (
          <article key={c.id} className="clip card" data-testid="clip-card">
            {c.exists ? <video src={c.url} controls preload="metadata" className="vertical-preview" /> : <div className="missing">File missing</div>}
            <div className="clip-body">
              <div className="row between">
                <strong className="ellipsis">{c.metadata.hook_title || c.metadata.title}</strong>
                <span className="score">{c.metadata.viral_score ?? "—"}</span>
              </div>
              <div className="muted small">
                {c.probe.width}×{c.probe.height} · {c.probe.duration.toFixed(1)}s · {(c.probe.size_bytes / 1e6).toFixed(1)} MB · {c.metadata.layout}
              </div>
              {c.preset && <div className="pill green">{c.preset}</div>}
              <p className="small">{c.metadata.reason}</p>
              <details>
                <summary>Captions</summary>
                <div className="caps">
                  {(["tiktok", "instagram"] as const).map((p) => (
                    <div key={p}>
                      <div className="row between"><b>{p}</b><button className="btn tiny ghost" onClick={() => copy(c.metadata.platform_captions[p], `${p} caption`)}>Copy</button></div>
                      <pre>{c.metadata.platform_captions[p]}</pre>
                    </div>
                  ))}
                  <div>
                    <div className="row between"><b>youtube</b><button className="btn tiny ghost" onClick={() => copy(`${c.metadata.platform_captions.youtube.title}\n\n${c.metadata.platform_captions.youtube.description}`, "YouTube title + description")}>Copy</button></div>
                    <pre>{c.metadata.platform_captions.youtube.title}{"\n\n"}{c.metadata.platform_captions.youtube.description}</pre>
                  </div>
                </div>
              </details>
              <div className="row gap wrap">
                <button className="btn small" onClick={() => copy(c.metadata.caption, "Caption")}>Copy caption</button>
                <button className="btn small ghost" onClick={() => copy(c.metadata.hashtags.join(" "), "Hashtags")}>Copy hashtags</button>
                <button className="btn small ghost" onClick={() => api.post(`/api/clips/${c.id}/open-folder`)}>Open folder</button>
                <a className="btn small ghost" href={c.url} download>Download</a>
                <button className="btn small ghost danger" onClick={() => remove(c)}>Delete</button>
              </div>
            </div>
          </article>
        ))}
      </div>
    </div>
  );
}
