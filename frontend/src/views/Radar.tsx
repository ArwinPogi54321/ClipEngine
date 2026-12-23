import { useCallback, useEffect, useMemo, useState } from "react";
import { AdapterInfo, api, Campaign, fmtMoney, Preset, Settings, timeAgo } from "../api";
import { on } from "../events";
import { navigate, ToastFn } from "../App";

interface Filters {
  max_min_followers: number | null;
  require_no_application: boolean;
  campaign_types: string[];
  require_budget: boolean;
  require_active: boolean;
  min_cpm: number;
  platforms: string[];
  keywords: string[];
  exclude_keywords: string[];
  treat_unknown_as_pass: boolean;
}

const TYPES = ["clipping", "ugc", "music", "unknown"];
const PLATFORMS = ["tiktok", "instagram", "youtube", "x"];

function stateClass(s?: string) {
  return s === "ok" ? "ok" : s === "blocked" ? "blocked" : s === "degraded" ? "warn" : s ? "bad" : "idle";
}

export default function Radar({ toast }: { toast: ToastFn }) {
  const [campaigns, setCampaigns] = useState<Campaign[]>([]);
  const [adapters, setAdapters] = useState<AdapterInfo[]>([]);
  const [status, setStatus] = useState<any>(null);
  const [filters, setFilters] = useState<Filters | null>(null);
  const [showAll, setShowAll] = useState(false);
  const [q, setQ] = useState("");
  const [src, setSrc] = useState("");
  const [sort, setSort] = useState("new");
  const [showFilters, setShowFilters] = useState(false);
  const [showImport, setShowImport] = useState(false);
  const [imp, setImp] = useState({ url: "", brief: "", cpm: "", title: "" });
  const [newSource, setNewSource] = useState({ url: "", label: "", kind: "auto" });
  const [freshKeys, setFreshKeys] = useState<Set<string>>(new Set());

  const load = useCallback(() => {
    api.get<Campaign[]>(`/api/campaigns?eligible=${showAll ? "false" : "true"}&q=${encodeURIComponent(q)}&source=${src}`).then(setCampaigns).catch(() => undefined);
    api.get<AdapterInfo[]>("/api/radar/adapters").then(setAdapters).catch(() => undefined);
    api.get("/api/radar/status").then(setStatus).catch(() => undefined);
  }, [showAll, q, src]);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    api.get<Settings>("/api/settings").then((s) => setFilters(s.radar.filters));
  }, []);

  useEffect(() => {
    const offs = [
      on("radar.poll_started", () => setStatus((s: any) => ({ ...(s || {}), polling: true }))),
      on("radar.poll_finished", () => load()),
      on("radar.adapter", () => api.get<AdapterInfo[]>("/api/radar/adapters").then(setAdapters)),
      on("campaign.new", (d: { campaigns: Campaign[] }) => {
        setFreshKeys((s) => new Set([...s, ...d.campaigns.map((c) => c.key)]));
        load();
      }),
      on("campaign.imported", () => load()),
      on("radar.filters_changed", () => load()),
    ];
    return () => offs.forEach((o) => o());
  }, [load]);

  const sorted = useMemo(() => {
    const cs = [...campaigns];
    if (sort === "cpm") cs.sort((a, b) => (b.cpm ?? -1) - (a.cpm ?? -1));
    else if (sort === "budget") cs.sort((a, b) => (b.budget_remaining ?? b.budget_total ?? -1) - (a.budget_remaining ?? a.budget_total ?? -1));
    else cs.sort((a, b) => b.first_seen - a.first_seen);
    return cs;
  }, [campaigns, sort]);

  const refresh = async () => {
    const r = await api.post<{ started: boolean; reason?: string }>("/api/radar/refresh");
    toast(r.started ? "Polling all campaign sources…" : `Poll already running`, "info");
    setStatus((s: any) => ({ ...(s || {}), polling: true }));
  };

  const saveFilters = async () => {
    if (!filters) return;
    await api.put("/api/settings", { radar: { filters } });
    toast("Filters saved, campaigns re-evaluated", "success");
    load();
  };

  const clipThis = async (c: Campaign) => {
    try {
      const p = await api.post<Preset>("/api/presets/from-campaign", { key: c.key });
      navigate("studio", { preset: p.id });
    } catch (e: any) {
      toast(e.message, "error");
    }
  };

  const doImport = async () => {
    try {
      const c = await api.post<Campaign & { note?: string }>("/api/campaigns/import", {
        url: imp.url, brief: imp.brief, title: imp.title || undefined, cpm: imp.cpm || undefined,
      });
      toast(`Imported: ${c.title}${c.note ? ` (${c.note})` : ""}`, "success");
      setImp({ url: "", brief: "", cpm: "", title: "" });
      setShowImport(false);
      load();
    } catch (e: any) {
      toast(e.message, "error");
    }
  };

  const addSource = async () => {
    try {
      await api.post("/api/radar/sources", newSource);
      setNewSource({ url: "", label: "", kind: "auto" });
      toast("Source added — it will be polled on the next refresh", "success");
      load();
    } catch (e: any) {
      toast(e.message, "error");
    }
  };

  const toggleAdapter = async (a: AdapterInfo) => {
    if (a.builtin) await api.put("/api/settings", { radar: { adapters: { [a.name]: !a.enabled } } });
    else {
      const s = await api.get<Settings>("/api/settings");
      const sources = (s.radar.custom_sources || []).map((x: any) => (x.id === a.id ? { ...x, enabled: !x.enabled } : x));
      await api.put("/api/settings", { radar: { custom_sources: sources } });
    }
    load();
  };

  const listInput = (v: string[]) => v.join(", ");
  const parseList = (s: string) => s.split(",").map((x) => x.trim()).filter(Boolean);

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>Campaign Radar</h1>
          <p className="muted">
            {status?.polling ? "Polling now…" : `Last poll ${timeAgo(status?.last_poll)}`}
            {status?.next_poll ? ` · next in ${Math.max(0, Math.round((status.next_poll - Date.now() / 1000) / 60))} min` : ""}
            {` · every ${status?.interval_min ?? "?"} min`}
          </p>
        </div>
        <div className="row gap">
          <button className="btn ghost" onClick={() => setShowImport((s) => !s)} data-testid="import-toggle">Import campaign</button>
          <button className="btn ghost" onClick={() => setShowFilters((s) => !s)}>Filters</button>
          <button className="btn primary" onClick={refresh} disabled={status?.polling} data-testid="refresh-btn">{status?.polling ? "Polling…" : "Refresh now"}</button>
        </div>
      </header>

      <div className="adapters" data-testid="adapters">
        {adapters.map((a) => (
          <div key={a.name} className={`adapter ${stateClass(a.status?.state)} ${a.enabled ? "" : "disabled"}`} title={a.status?.message || ""}>
            <div className="row between">
              <a href={a.homepage} target="_blank" rel="noreferrer" className="adapter-name">{a.label}</a>
              <label className="switch small"><input type="checkbox" checked={a.enabled} onChange={() => toggleAdapter(a)} /><span /></label>
            </div>
            <div className="adapter-state">
              <span className={`dot ${stateClass(a.status?.state)}`} /> {a.status?.state ?? "not polled"}
              {a.status?.method ? <span className="muted"> · {a.status.method}</span> : null}
            </div>
            {a.status && <div className="muted small">{a.status.eligible_count}/{a.status.count} match · {timeAgo(a.status.last_run)}</div>}
            {a.status?.state && a.status.state !== "ok" && <div className="adapter-msg">{a.status.message}</div>}
          </div>
        ))}
      </div>

      {showImport && (
        <section className="card">
          <h3>Manual import</h3>
          <p className="muted small">For sites behind a bot wall or login: paste the campaign link and its brief. Rate, hashtags, @mentions, follower minimums and disclosure rules are parsed from the text.</p>
          <div className="grid2">
            <input className="input" placeholder="Campaign URL" value={imp.url} onChange={(e) => setImp({ ...imp, url: e.target.value })} />
            <input className="input" placeholder="Title (optional)" value={imp.title} onChange={(e) => setImp({ ...imp, title: e.target.value })} />
          </div>
          <textarea className="input" rows={5} placeholder="Paste brief: rate ($ per 1K views), required hashtags, rules…" value={imp.brief} onChange={(e) => setImp({ ...imp, brief: e.target.value })} />
          <div className="row gap">
            <input className="input xs" placeholder="$/1K" value={imp.cpm} onChange={(e) => setImp({ ...imp, cpm: e.target.value })} />
            <button className="btn primary" onClick={doImport} data-testid="import-btn">Import</button>
          </div>
          <h4>Watch another site</h4>
          <div className="row gap wrap">
            <input className="input grow" placeholder="https://newclipsite.com/campaigns (JSON, RSS or HTML)" value={newSource.url} onChange={(e) => setNewSource({ ...newSource, url: e.target.value })} />
            <input className="input" placeholder="Label" value={newSource.label} onChange={(e) => setNewSource({ ...newSource, label: e.target.value })} />
            <select className="select" value={newSource.kind} onChange={(e) => setNewSource({ ...newSource, kind: e.target.value })}>
              <option value="auto">Auto-detect</option><option value="json">JSON</option><option value="rss">RSS/Atom</option><option value="html">HTML page</option>
            </select>
            <button className="btn" onClick={addSource}>Add source</button>
          </div>
          {adapters.filter((a) => !a.builtin).length > 0 && (
            <div className="tags">
              {adapters.filter((a) => !a.builtin).map((a) => (
                <span key={a.name} className="tag">{a.label} <button className="x" onClick={() => api.del(`/api/radar/sources/${a.id}`).then(load)}>×</button></span>
              ))}
            </div>
          )}
        </section>
      )}

      {showFilters && filters && (
        <section className="card filters" data-testid="filters">
          <h3>Eligibility filters</h3>
          <div className="filter-grid">
            <label>Max follower requirement
              <input className="input" type="number" min={0} value={filters.max_min_followers ?? ""} onChange={(e) => setFilters({ ...filters, max_min_followers: e.target.value === "" ? null : +e.target.value })} />
            </label>
            <label>Min rate ($ / 1K views)
              <input className="input" type="number" min={0} step={0.1} value={filters.min_cpm} onChange={(e) => setFilters({ ...filters, min_cpm: +e.target.value })} />
            </label>
            <label>Keywords (any)
              <input className="input" value={listInput(filters.keywords)} onChange={(e) => setFilters({ ...filters, keywords: parseList(e.target.value) })} placeholder="podcast, gaming" />
            </label>
            <label>Exclude keywords
              <input className="input" value={listInput(filters.exclude_keywords)} onChange={(e) => setFilters({ ...filters, exclude_keywords: parseList(e.target.value) })} placeholder="casino, crypto" />
            </label>
          </div>
          <div className="checks">
            <span className="muted">Campaign types:</span>
            {TYPES.map((t) => (
              <label key={t} className="check">
                <input type="checkbox" checked={filters.campaign_types.includes(t)} onChange={(e) => setFilters({ ...filters, campaign_types: e.target.checked ? [...filters.campaign_types, t] : filters.campaign_types.filter((x) => x !== t) })} /> {t}
              </label>
            ))}
          </div>
          <div className="checks">
            <span className="muted">Platforms (any):</span>
            {PLATFORMS.map((p) => (
              <label key={p} className="check">
                <input type="checkbox" checked={filters.platforms.includes(p)} onChange={(e) => setFilters({ ...filters, platforms: e.target.checked ? [...filters.platforms, p] : filters.platforms.filter((x) => x !== p) })} /> {p}
              </label>
            ))}
          </div>
          <div className="checks">
            {([
              ["require_no_application", "No application required"], ["require_budget", "Budget remaining > 0"],
              ["require_active", "Active only"], ["treat_unknown_as_pass", "Unknown fields pass"],
            ] as [keyof Filters, string][]).map(([k, label]) => (
              <label key={k} className="check">
                <input type="checkbox" checked={!!filters[k]} onChange={(e) => setFilters({ ...filters, [k]: e.target.checked })} /> {label}
              </label>
            ))}
          </div>
          <button className="btn primary" onClick={saveFilters} data-testid="save-filters">Save filters</button>
        </section>
      )}

      <div className="toolbar">
        <input className="input grow" placeholder="Search campaigns…" value={q} onChange={(e) => setQ(e.target.value)} />
        <select className="select" value={src} onChange={(e) => setSrc(e.target.value)}>
          <option value="">All sources</option>
          {adapters.map((a) => <option key={a.name} value={a.name}>{a.label}</option>)}
          <option value="manual">Manual imports</option>
        </select>
        <select className="select" value={sort} onChange={(e) => setSort(e.target.value)}>
          <option value="new">Newest</option><option value="cpm">Highest $/1K</option><option value="budget">Most budget</option>
        </select>
        <label className="check"><input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} /> Show excluded</label>
        <span className="muted small">{sorted.length} campaigns</span>
      </div>

      <div className="campaign-grid" data-testid="campaign-grid">
        {sorted.map((c) => (
          <article key={c.key} className={`campaign ${c.eligible ? "" : "excluded"} ${freshKeys.has(c.key) ? "fresh" : ""}`} data-testid="campaign-card">
            <div className="campaign-head">
              {c.thumbnail ? <img src={c.thumbnail} alt="" loading="lazy" referrerPolicy="no-referrer" /> : <div className="thumb-ph">{(c.brand || c.title || "?").slice(0, 1)}</div>}
              <div className="grow">
                <div className="row gap wrap">
                  <span className="source-chip">{adapters.find((a) => a.name === c.source)?.label ?? c.source}</span>
                  {freshKeys.has(c.key) && <span className="pill hot">NEW</span>}
                  <span className={`pill type-${c.campaign_type}`}>{c.campaign_type}</span>
                </div>
                <h4 className="campaign-title">{c.title}</h4>
                {c.brand && <div className="muted small">{c.brand}</div>}
              </div>
            </div>
            <div className="campaign-stats">
              <div><span>Rate</span><b>{c.cpm != null ? `$${c.cpm}/1K` : "—"}</b></div>
              <div><span>{c.budget_remaining != null ? "Budget left" : "Budget"}</span><b>{fmtMoney(c.budget_remaining ?? c.budget_total)}</b></div>
              <div><span>Followers</span><b>{c.min_followers == null ? "?" : c.min_followers === 0 ? "none" : c.min_followers.toLocaleString()}</b></div>
              <div><span>Apply</span><b>{c.application_required == null ? "?" : c.application_required ? "required" : "open"}</b></div>
            </div>
            <div className="tags">
              {c.platforms.map((p) => <span key={p} className="tag plat">{p}</span>)}
              {c.hashtags.slice(0, 4).map((t) => <span key={t} className="tag">{t}</span>)}
              {c.required_mentions.slice(0, 3).map((t) => <span key={t} className="tag">{t}</span>)}
            </div>
            {!c.eligible && <div className="reasons">Excluded: {c.reasons.join(" · ")}</div>}
            {c.description && <p className="desc">{c.description.slice(0, 180)}{c.description.length > 180 ? "…" : ""}</p>}
            <div className="row gap campaign-actions">
              <button className="btn primary small" onClick={() => clipThis(c)} data-testid="clip-this">Clip This</button>
              {c.url && <a className="btn ghost small" href={c.url} target="_blank" rel="noreferrer">Open ↗</a>}
              <span className="muted small grow right">seen {timeAgo(c.first_seen)}</span>
            </div>
          </article>
        ))}
        {sorted.length === 0 && (
          <div className="empty">
            {status?.polling ? "Polling campaign sources…" : "No campaigns match. Try “Show excluded”, loosen filters, or hit Refresh."}
          </div>
        )}
      </div>
    </div>
  );
}
