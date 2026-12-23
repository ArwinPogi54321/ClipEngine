// Typed client for the ClipEngine FastAPI backend.

export interface Highlight {
  id: string;
  title: string;
  hook_title?: string;
  hook_text?: string;
  start_time: number;
  end_time: number;
  score: number;
  hook_sentence?: string;
  virality_reason?: string;
  provider?: string;
  transcript?: string;
  layout?: string;
  tier?: Tier;
  virality?: Partial<Record<RubricKey | "total", number>>;
  justification?: Partial<Record<RubricKey, string>>;
  pillars?: string[];
  why?: string;
  fixes?: string[];
  prosody_tags?: string[];
  duplicate_of?: string | null;
  selected?: boolean;
  candidate_source?: string;
}

export type Tier = "ready" | "quick_fix" | "skip";
export type RubricKey = "opening_hook" | "viral_pillar" | "audio_energy" | "narrative_payoff" | "pacing_density" | "visual_framing";
export const RUBRIC: { key: RubricKey; label: string; max: number }[] = [
  { key: "opening_hook", label: "Opening hook", max: 25 },
  { key: "viral_pillar", label: "Viral pillar", max: 25 },
  { key: "audio_energy", label: "Audio energy", max: 15 },
  { key: "narrative_payoff", label: "Payoff", max: 15 },
  { key: "pacing_density", label: "Pacing", max: 10 },
  { key: "visual_framing", label: "Framing", max: 10 },
];
export const tierOf = (h: Highlight): Tier =>
  h.tier ?? (h.score >= 80 ? "ready" : h.score >= 60 ? "quick_fix" : "skip");

export interface Word { start: number; end: number; word: string; prob?: number }
export interface Sentence { start: number; end: number; text: string }
export interface SceneInfo { index: number; t0: number; t1: number; mode: string; auto_mode: string; live_faces: number }

export interface Project {
  id: string;
  title: string;
  source: string;
  duration: number;
  media: { width: number; height: number; fps: number; has_audio: boolean };
  provider: string;
  provider_error?: string | null;
  highlights: Highlight[];
  brief?: string;
  word_count: number;
  language?: string;
  segments: { start: number; end: number; text: string }[];
  source_url: string;
  created_at: number;
  facecam_box?: number[] | null;
  facecam_box_auto?: number[] | null;
}

export interface ProjectSummary {
  id: string;
  title: string;
  source: string;
  created_at: number;
  duration: number;
  provider: string;
  highlight_count: number;
}

export interface Job {
  id: string;
  kind: string;
  title: string;
  status: "queued" | "running" | "done" | "error" | "cancelled";
  progress: number;
  message: string;
  error?: string | null;
  created_at: number;
  started_at?: number | null;
  finished_at?: number | null;
  meta?: Record<string, unknown>;
  logs?: string[];
  result?: any;
}

export interface Campaign {
  key: string;
  source: string;
  external_id: string;
  title: string;
  url: string;
  brand: string;
  description: string;
  campaign_type: string;
  payout_type: string;
  cpm: number | null;
  budget_total: number | null;
  budget_remaining: number | null;
  min_followers: number | null;
  application_required: boolean | null;
  status: string;
  platforms: string[];
  hashtags: string[];
  required_mentions: string[];
  disclosure_required: boolean | null;
  thumbnail: string;
  category: string;
  eligible: boolean;
  reasons: string[];
  first_seen: number;
  last_seen?: number;
  notified_at?: number | null;
  manual?: boolean;
  extra?: Record<string, any>;
}

export interface AdapterInfo {
  name: string;
  label: string;
  homepage: string;
  builtin: boolean;
  enabled: boolean;
  kind?: string;
  id?: string;
  status?: {
    state: string;
    message: string;
    method: string;
    count: number;
    eligible_count: number;
    last_run: number;
    last_ok: number | null;
  } | null;
}

export interface Preset {
  id: string;
  name: string;
  campaign_id?: string;
  campaign_url?: string;
  source?: string;
  cpm?: number | null;
  brief?: string;
  platforms?: string[];
  required_hashtags: string[];
  required_mentions: string[];
  extra_hashtags: string[];
  disclosure: { enabled: boolean; text: string; hashtag: string; overlay: boolean };
  watermark: { path: string; position: string; opacity: number; scale: number };
  cta: string;
  layout?: string | null;
  budget_remaining?: number | null;
}

export interface ClipRecord {
  id: string;
  project_id: string;
  path: string;
  url: string;
  exists: boolean;
  created_at: number;
  project_title?: string;
  preset?: string | null;
  probe: { duration: number; width: number; height: number; fps: number; size_bytes: number };
  metadata: {
    hook_title: string;
    title: string;
    viral_score: number;
    reason: string;
    caption: string;
    hashtags: string[];
    platform_captions: { tiktok: string; instagram: string; youtube: { title: string; description: string } };
    layout: string;
    dead_air_removed_s: number;
    duration: number;
    resolution: string;
    encoder: string;
    disclosure: boolean;
    watermark: boolean;
  };
}

export interface Account {
  id: string;
  platform: "tiktok" | "youtube" | "instagram";
  handle: string;
  name: string;
  browser: string;
  created_at: number;
  last_opened_at: number | null;
}

export interface AccountsResponse {
  accounts: Account[];
  browsers: { id: string; label: string }[];
}

export type Settings = Record<string, any>;

async function req<T>(method: string, url: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method, headers: {} };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.body = JSON.stringify(body);
    (init.headers as Record<string, string>)["Content-Type"] = "application/json";
  }
  const r = await fetch(url, init);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      msg = j.detail ? (typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail)) : msg;
    } catch {
      /* not json */
    }
    throw new Error(msg);
  }
  return (await r.json()) as T;
}

export const api = {
  get: <T>(u: string) => req<T>("GET", u),
  post: <T>(u: string, b?: unknown) => req<T>("POST", u, b ?? {}),
  put: <T>(u: string, b: unknown) => req<T>("PUT", u, b),
  del: <T>(u: string) => req<T>("DELETE", u),
};

export const fmtTime = (s: number) => {
  if (!isFinite(s)) return "0:00";
  const m = Math.floor(s / 60);
  const sec = s - m * 60;
  return `${m}:${sec.toFixed(1).padStart(4, "0")}`;
};

export const fmtMoney = (v: number | null | undefined) =>
  v === null || v === undefined ? "—" : v >= 100 ? `$${Math.round(v).toLocaleString()}` : `$${v.toFixed(2)}`;

export const timeAgo = (ts?: number | null) => {
  if (!ts) return "never";
  const d = Date.now() / 1000 - ts;
  if (d < 60) return `${Math.max(1, Math.round(d))}s ago`;
  if (d < 3600) return `${Math.round(d / 60)}m ago`;
  if (d < 86400) return `${Math.round(d / 3600)}h ago`;
  return `${Math.round(d / 86400)}d ago`;
};

export async function copyText(t: string) {
  try {
    await navigator.clipboard.writeText(t);
    return true;
  } catch {
    const ta = document.createElement("textarea");
    ta.value = t;
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  }
}
