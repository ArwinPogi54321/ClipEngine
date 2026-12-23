import { FormEvent, useCallback, useEffect, useState } from "react";
import { Account, AccountsResponse, api, timeAgo } from "../api";
import type { ToastFn } from "../App";

const PLATFORMS = [
  { id: "tiktok", label: "TikTok" },
  { id: "youtube", label: "YouTube" },
  { id: "instagram", label: "Instagram" },
] as const;

const EMPTY = { platform: "tiktok", handle: "", name: "", browser: "" };

export default function Accounts({ toast }: { toast: ToastFn }) {
  const [data, setData] = useState<AccountsResponse | null>(null);
  const [error, setError] = useState("");
  const [form, setForm] = useState(EMPTY);
  const [editing, setEditing] = useState<string | null>(null);
  const [busy, setBusy] = useState("");

  const load = useCallback(
    () =>
      api.get<AccountsResponse>("/api/accounts").then((d) => { setData(d); setError(""); }).catch((e: Error) =>
        setError(e.message === "not found" ? "Close ClipEngine and open start.bat again to finish adding this page." : e.message),
      ),
    [],
  );
  useEffect(() => { load(); }, [load]);

  const reset = () => { setEditing(null); setForm({ ...EMPTY, platform: form.platform }); };

  const save = async (e: FormEvent) => {
    e.preventDefault();
    try {
      const a = editing ? await api.put<Account>(`/api/accounts/${editing}`, form) : await api.post<Account>("/api/accounts", form);
      toast(`@${a.handle} saved`, "success");
      reset();
      load();
    } catch (err: any) {
      toast(err.message, "error");
    }
  };

  const open = async (a: Account) => {
    setBusy(a.id);
    try {
      const r = await api.post<{ browser: string }>(`/api/accounts/${a.id}/open`);
      toast(a.last_opened_at ? `Opening @${a.handle} in ${r.browser}` : `Sign in to @${a.handle} in the ${r.browser} window. You only need to do this once.`, "success");
      load();
    } catch (err: any) {
      toast(err.message, "error");
    } finally {
      setBusy("");
    }
  };

  const remove = async (a: Account) => {
    if (!confirm(`Remove @${a.handle}? This also deletes its saved sign-in from this PC. The account itself is not affected.`)) return;
    try {
      await api.del(`/api/accounts/${a.id}`);
      if (editing === a.id) reset();
      load();
    } catch (err: any) {
      toast(err.message, "error");
    }
  };

  const edit = (a: Account) => {
    setEditing(a.id);
    setForm({ platform: a.platform, handle: a.handle, name: a.name, browser: a.browser });
  };

  const browsers = data?.browsers ?? [];

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>Accounts</h1>
          <p className="muted">Press an account to open it in its own browser window. Sign in there the first time and it stays signed in.</p>
        </div>
      </header>

      {error && <div className="card err" data-testid="accounts-error">{error}</div>}

      <form className="card" onSubmit={save} data-testid="account-form">
        <h3>{editing ? "Edit account" : "Add an account"}</h3>
        <div className="account-form">
          <label>Platform
            <select className="select" value={form.platform} disabled={!!editing} onChange={(e) => setForm({ ...form, platform: e.target.value })} data-testid="account-platform">
              {PLATFORMS.map((p) => <option key={p.id} value={p.id}>{p.label}</option>)}
            </select>
          </label>
          <label>Handle
            <input className="input" required placeholder="@myclips" value={form.handle} onChange={(e) => setForm({ ...form, handle: e.target.value })} data-testid="account-handle" />
          </label>
          <label>Name (optional)
            <input className="input" maxLength={80} placeholder="Gaming clips" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} data-testid="account-name" />
          </label>
          {browsers.length > 1 && (
            <label>Browser
              <select className="select" value={form.browser} onChange={(e) => setForm({ ...form, browser: e.target.value })} data-testid="account-browser">
                <option value="">Automatic ({browsers[0].label})</option>
                {browsers.map((b) => <option key={b.id} value={b.id}>{b.label}</option>)}
              </select>
            </label>
          )}
          <div className="row gap">
            <button className="btn primary" type="submit" data-testid="account-save">{editing ? "Save" : "Add account"}</button>
            {editing && <button className="btn ghost" type="button" onClick={reset}>Cancel</button>}
          </div>
        </div>
        {editing && <p className="muted small">If you change the browser, you'll need to sign in again there.</p>}
      </form>

      {data && data.accounts.length === 0 && <div className="empty">No accounts yet. Add your first one above.</div>}

      {PLATFORMS.map((p) => {
        const list = (data?.accounts ?? []).filter((a) => a.platform === p.id);
        if (!list.length) return null;
        return (
          <section key={p.id}>
            <h4>{p.label}</h4>
            <div className="account-grid">
              {list.map((a) => (
                <article key={a.id} className="card account" data-testid="account-card">
                  <button className="account-open" onClick={() => open(a)} disabled={busy === a.id} data-testid="account-open">
                    <span className={`account-avatar ${a.platform}`}>{(a.name || a.handle)[0].toUpperCase()}</span>
                    <span className="grow">
                      <strong className="ellipsis">{a.name || `@${a.handle}`}</strong>
                      <span className="muted small ellipsis">{a.name ? `@${a.handle}` : p.label}</span>
                    </span>
                    <span className="btn small primary">{a.last_opened_at ? "Open" : "Log in"}</span>
                  </button>
                  <div className="row between">
                    <span className="muted small">{a.last_opened_at ? `Opened ${timeAgo(a.last_opened_at)}` : "Not opened yet"}</span>
                    <span className="row gap">
                      <button className="btn tiny ghost" onClick={() => edit(a)}>Edit</button>
                      <button className="btn tiny ghost danger" onClick={() => remove(a)}>Remove</button>
                    </span>
                  </div>
                </article>
              ))}
            </div>
          </section>
        );
      })}

      <p className="muted small">ClipEngine never sees your passwords. Sign-ins are kept by your browser in this project's <code>data</code> folder, so don't share that folder with anyone.</p>
    </div>
  );
}
