// Single shared EventSource with typed listeners + a small WebAudio ping.
type Handler = (data: any, evt: { type: string; ts: number }) => void;

const handlers = new Map<string, Set<Handler>>();
let source: EventSource | null = null;
let connected = false;
const statusListeners = new Set<(c: boolean) => void>();

const TYPES = [
  "job.created", "job.progress", "job.finished", "job.log", "clip.created",
  "campaign.new", "campaign.imported", "radar.poll_started", "radar.poll_finished",
  "radar.adapter", "radar.baseline", "radar.filters_changed",
];

function connect() {
  if (source) return;
  source = new EventSource("/api/events");
  source.onopen = () => {
    connected = true;
    statusListeners.forEach((l) => l(true));
  };
  source.onerror = () => {
    connected = false;
    statusListeners.forEach((l) => l(false));
  };
  for (const t of TYPES) {
    source.addEventListener(t, (e) => {
      try {
        const evt = JSON.parse((e as MessageEvent).data);
        handlers.get(t)?.forEach((h) => h(evt.data, evt));
        handlers.get("*")?.forEach((h) => h(evt.data, evt));
      } catch {
        /* ignore malformed */
      }
    });
  }
}

export function on(type: string, h: Handler): () => void {
  connect();
  if (!handlers.has(type)) handlers.set(type, new Set());
  handlers.get(type)!.add(h);
  return () => handlers.get(type)!.delete(h);
}

export function onConnection(l: (c: boolean) => void): () => void {
  connect();
  statusListeners.add(l);
  l(connected);
  return () => statusListeners.delete(l);
}

let ctx: AudioContext | null = null;
export function ping() {
  try {
    ctx = ctx || new AudioContext();
    const now = ctx.currentTime;
    [880, 1320].forEach((f, i) => {
      const o = ctx!.createOscillator();
      const g = ctx!.createGain();
      o.type = "sine";
      o.frequency.value = f;
      g.gain.setValueAtTime(0.0001, now + i * 0.16);
      g.gain.exponentialRampToValueAtTime(0.25, now + i * 0.16 + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, now + i * 0.16 + 0.22);
      o.connect(g).connect(ctx!.destination);
      o.start(now + i * 0.16);
      o.stop(now + i * 0.16 + 0.25);
    });
  } catch {
    /* audio blocked until user gesture */
  }
}
