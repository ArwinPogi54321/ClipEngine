import { useCallback, useEffect, useState } from "react";
import { api, Campaign, Settings as SettingsT } from "./api";
import { on, onConnection, ping } from "./events";
import Studio from "./views/Studio";
import Radar from "./views/Radar";
import Library from "./views/Library";
import Accounts from "./views/Accounts";
import Settings from "./views/Settings";

type Route = "studio" | "radar" | "library" | "accounts" | "settings";

export interface Toast {
  id: number;
  text: string;
  kind: "info" | "success" | "error" | "campaign";
  href?: string;
}

function parseHash(): { route: Route; params: URLSearchParams } {
  const h = window.location.hash.replace(/^#\/?/, "");
  const [path, qs] = h.split("?");
  const route = (["studio", "radar", "library", "accounts", "settings"].includes(path) ? path : "studio") as Route;
  return { route, params: new URLSearchParams(qs || "") };
}

export function navigate(route: Route, params?: Record<string, string>) {
  const qs = params ? "?" + new URLSearchParams(params).toString() : "";
  window.location.hash = `#/${route}${qs}`;
}

let toastSeq = 1;

export default function App() {
  const [{ route, params }, setLoc] = useState(parseHash());
  const [toasts, setToasts] = useState<Toast[]>([]);
  const [newCount, setNewCount] = useState(0);
  const [activeJobs, setActiveJobs] = useState(0);
  const [connected, setConnected] = useState(false);
  const [settings, setSettings] = useState<SettingsT | null>(null);

  const toast = useCallback((text: string, kind: Toast["kind"] = "info", href?: string) => {
    const id = toastSeq++;
    setToasts((t) => [...t.slice(-4), { id, text, kind, href }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), kind === "campaign" ? 12000 : 5000);
  }, []);

  useEffect(() => {
    const f = () => setLoc(parseHash());
    window.addEventListener("hashchange", f);
    return () => window.removeEventListener("hashchange", f);
  }, []);

  useEffect(() => {
    api.get<SettingsT>("/api/settings").then(setSettings).catch(() => undefined);
  }, []);

  useEffect(() => onConnection(setConnected), []);

  useEffect(() => {
    const refreshJobs = () =>
      api.get<{ status: string }[]>("/api/jobs").then((js) =>
        setActiveJobs(js.filter((j) => j.status === "running" || j.status === "queued").length),
      ).catch(() => undefined);
    refreshJobs();
    const offs = [
      on("job.created", refreshJobs),
      on("job.finished", (j) => {
        refreshJobs();
        if (j.status === "done") toast(`✓ ${j.title}`, "success");
        else if (j.status === "error") toast(`✗ ${j.title}: ${j.error ?? "failed"}`, "error");
      }),
      on("campaign.new", (d: { campaigns: Campaign[]; test?: boolean }) => {
        const n = d.campaigns.length;
        setNewCount((c) => c + n);
        if (settings?.notifications?.ui_sound !== false) ping();
        const first = d.campaigns[0];
        toast(
          `🎯 ${n} new campaign${n > 1 ? "s" : ""}: ${first?.title ?? ""}${first?.cpm != null ? ` · $${first.cpm}/1K` : ""}`,
          "campaign",
          "#/radar",
        );
      }),
      on("radar.baseline", (d) => {
        if (d.eligible) toast(`Radar baseline for ${d.source}: ${d.eligible} matching campaigns indexed`, "info");
      }),
    ];
    return () => offs.forEach((o) => o());
  }, [toast, settings]);

  useEffect(() => {
    document.title = newCount ? `(${newCount}) ClipEngine` : "ClipEngine";
  }, [newCount]);

  useEffect(() => {
    if (route === "radar") setNewCount(0);
  }, [route]);

  const nav: { id: Route; label: string; badge?: number }[] = [
    { id: "studio", label: "Clipping Studio" },
    { id: "radar", label: "Campaign Radar", badge: newCount },
    { id: "library", label: "Library & Queue", badge: activeJobs },
    { id: "accounts", label: "Accounts" },
    { id: "settings", label: "Settings" },
  ];

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <span className="logo">▶</span>
          <div>
            <div className="brand-name">ClipEngine</div>
            <div className="brand-sub">local-first clipping</div>
          </div>
        </div>
        <nav>
          {nav.map((n) => (
            <a key={n.id} href={`#/${n.id}`} className={route === n.id ? "active" : ""} data-testid={`nav-${n.id}`}>
              <span>{n.label}</span>
              {n.badge ? <span className={`badge ${n.id === "radar" ? "badge-hot" : ""}`}>{n.badge}</span> : null}
            </a>
          ))}
        </nav>
        <div className="conn">
          <span className={`dot ${connected ? "ok" : "bad"}`} /> {connected ? "Live" : "Reconnecting…"}
        </div>
      </aside>
      <main className="main">
        {route === "studio" && <Studio params={params} toast={toast} />}
        {route === "radar" && <Radar toast={toast} />}
        {route === "library" && <Library toast={toast} />}
        {route === "accounts" && <Accounts toast={toast} />}
        {route === "settings" && <Settings toast={toast} onSaved={setSettings} />}
      </main>
      <div className="toasts">
        {toasts.map((t) => (
          <div key={t.id} className={`toast toast-${t.kind}`} onClick={() => t.href && (window.location.hash = t.href)}>
            {t.text}
          </div>
        ))}
      </div>
    </div>
  );
}

export type ToastFn = (text: string, kind?: Toast["kind"], href?: string) => void;
