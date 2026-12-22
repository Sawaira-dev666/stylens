"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import Navbar from "../../components/Navbar";
import AnnotatedImage from "../../components/AnnotatedImage";
import Typewriter from "../../components/Typewriter";
import { api, clearSession, getSession } from "../../lib/api";

const OCCASIONS = ["casual", "smart casual", "office", "formal", "party", "date night", "sport"];
const STAGES = ["Preprocessing image…", "Detecting garments…", "Measuring colours…", "Writing your styling report…"];
const LAT_LABELS = { preprocess: "Preprocess", detection: "Detection", segmentation: "Segmentation", colour: "Colour", generation: "Generation" };

function HistoryThumb({ scan }) {
  const [url, setUrl] = useState(null);
  useEffect(() => {
    let alive = true, u;
    api.imageUrl(scan.id).then((x) => { u = x; if (alive) setUrl(x); }).catch(() => {});
    return () => { alive = false; if (u) URL.revokeObjectURL(u); };
  }, [scan.id]);
  return <div className="thumb" style={url ? { backgroundImage: `url(${url})` } : {}}>{!url && "loading…"}</div>;
}

export default function Dashboard() {
  const router = useRouter();
  const inputRef = useRef(null);
  const [session, setSess] = useState(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [occasion, setOccasion] = useState("casual");
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const [stage, setStage] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [history, setHistory] = useState(null);
  const [q, setQ] = useState("");
  const [filter, setFilter] = useState("");
  const [toast, setToast] = useState("");

  const flash = (m) => { setToast(m); setTimeout(() => setToast(""), 2600); };

  useEffect(() => {
    const s = getSession();
    if (!s) router.replace("/auth"); else setSess(s);
  }, [router]);

  const loadHistory = useCallback(async () => {
    try { setHistory((await api.list(q, filter)).items); } catch (e) { setError(e.message); setHistory([]); }
  }, [q, filter]);

  useEffect(() => { if (session) { const t = setTimeout(loadHistory, 250); return () => clearTimeout(t); } }, [session, loadHistory]);

  useEffect(() => {
    if (!busy) return;
    const id = setInterval(() => setStage((s) => Math.min(s + 1, STAGES.length - 1)), 900);
    return () => clearInterval(id);
  }, [busy]);

  function choose(f) {
    if (!f) return;
    if (!["image/jpeg", "image/png", "image/webp"].includes(f.type)) return setError("Please choose a JPEG, PNG or WebP image.");
    if (f.size > 8 * 1024 * 1024) return setError("Image must be 8 MB or smaller.");
    setError(""); setResult(null);
    if (preview) URL.revokeObjectURL(preview);
    setFile(f); setPreview(URL.createObjectURL(f));
  }

  async function analyse() {
    if (!file) return;
    setBusy(true); setStage(0); setError(""); setResult(null);
    try {
      const r = await api.scan(file, occasion);
      setResult(r);
      loadHistory();
    } catch (e) { setError(e.message); }
    setBusy(false);
  }

  async function openScan(s) {
    try {
      const url = await api.imageUrl(s.id);
      setFile(null); setPreview(url); setResult(s); setOccasion(s.occasion);
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (e) { setError(e.message); }
  }

  async function rate(v) {
    try { await api.feedback(result.id, v); setResult({ ...result, feedback: v }); flash("Thanks for the feedback!"); } catch (e) { setError(e.message); }
  }

  async function del(e, id) {
    e.stopPropagation();
    if (!confirm("Delete this scan and its image?")) return;
    try { await api.remove(id); if (result?.id === id) { setResult(null); setPreview(null); } loadHistory(); flash("Scan deleted"); } catch (er) { setError(er.message); }
  }

  async function deleteAccount() {
    if (!confirm("Permanently delete your account, scans and images? This cannot be undone.")) return;
    try { await api.deleteAccount(); clearSession(); router.replace("/"); } catch (e) { setError(e.message); }
  }

  function logout() { clearSession(); router.replace("/auth"); }
  if (!session) return null;

  const maxLat = result ? Math.max(...Object.keys(LAT_LABELS).map((k) => result.latency_ms[k] || 0), 1) : 1;

  return (
    <>
      <Navbar>
        <Link href="/models" className="btn ghost sm">Model report</Link>
        <span style={{ color: "var(--muted)", fontSize: ".88rem" }}>{session.email}</span>
        <button className="btn ghost sm" onClick={logout}>Sign out</button>
      </Navbar>
      <main className="container">
        <div className="dash">
          {/* ---------------- left: upload / preview ---------------- */}
          <section className="card reveal">
            <h2 style={{ marginBottom: 14 }}>Analyse an outfit</h2>
            {!preview ? (
              <div
                className={`drop ${over ? "over" : ""}`}
                onClick={() => inputRef.current?.click()}
                onDragOver={(e) => { e.preventDefault(); setOver(true); }}
                onDragLeave={() => setOver(false)}
                onDrop={(e) => { e.preventDefault(); setOver(false); choose(e.dataTransfer.files?.[0]); }}
                role="button" tabIndex={0}
                onKeyDown={(e) => e.key === "Enter" && inputRef.current?.click()}
              >
                <div><span className="big">📸</span><h3>Drop a photo here</h3><p>or click to browse · JPEG, PNG, WebP · max 8 MB</p></div>
              </div>
            ) : (
              <div className="fade" style={{ textAlign: "center" }}>
                <AnnotatedImage src={preview} detections={result?.detections} scanning={busy} />
              </div>
            )}
            <input ref={inputRef} type="file" accept="image/jpeg,image/png,image/webp" hidden onChange={(e) => choose(e.target.files?.[0])} />

            <div className="row" style={{ marginTop: 18 }}>
              <div style={{ flex: 1, minWidth: 160 }}>
                <select className="input" value={occasion} onChange={(e) => setOccasion(e.target.value)} aria-label="Occasion" disabled={busy}>
                  {OCCASIONS.map((o) => <option key={o} value={o}>{o[0].toUpperCase() + o.slice(1)}</option>)}
                </select>
              </div>
              {preview && <button className="btn ghost" onClick={() => { setFile(null); setPreview(null); setResult(null); }} disabled={busy}>Clear</button>}
              <button className="btn" onClick={analyse} disabled={!file || busy}>{busy ? <><div className="spinner" /> Analysing</> : "Analyse outfit ✦"}</button>
            </div>
            {busy && (<><div className="progress"><div /></div><div className="status-txt" key={stage}>{STAGES[stage]}</div></>)}
            {error && <div className="error" key={error}>{error}</div>}
          </section>

          {/* ---------------- right: report ---------------- */}
          <section className="card reveal" style={{ "--i": 1 }}>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <h2>Styling report</h2>
              {result && <span className={`badge ${result.mode === "demo" ? "warn" : ""}`}>{result.mode === "demo" ? "Demo detector" : "YOLOv8n"} · {result.engine}</span>}
            </div>
            {!result ? (
              <p style={{ color: "var(--muted)", marginTop: 14 }}>Your detected items, colour palette and personalised advice will appear here.</p>
            ) : (
              <div className="fade" key={result.id}>
                {result.mode === "demo" && (
                  <p className="disclaimer" style={{ marginTop: 10 }}>
                    Demo mode: no trained detector weights found, so garment regions are estimated heuristically. Add <code>weights/best.pt</code> for real detection.
                  </p>
                )}
                <div className="swatches">
                  {result.detections.length === 0 && <span style={{ color: "var(--muted)" }}>No garments detected.</span>}
                  {result.detections.map((d, i) => (
                    <div className="sw" key={i} style={{ "--i": i }}>
                      <b style={{ background: d.hex, border: d.colour === "unknown" ? "1px dashed rgba(255,255,255,.5)" : undefined }} />
                      <div>{d.name || d.label}<small>{d.colour === "unknown" ? "colour unclear" : d.colour}</small></div>
                    </div>
                  ))}
                </div>
                <div className="advice"><Typewriter text={result.advice} /></div>
                <div className="lat">
                  {Object.entries(LAT_LABELS).map(([k, label]) => (
                    <div className="lat-row" key={k}>
                      <span>{label}</span>
                      <div className="lat-bar"><div style={{ width: `${((result.latency_ms[k] || 0) / maxLat) * 100}%` }} /></div>
                      <span>{result.latency_ms[k] ?? 0} ms</span>
                    </div>
                  ))}
                  <div className="lat-row"><b style={{ color: "var(--text)" }}>Total</b><span /><b style={{ color: "var(--blue-300)" }}>{result.latency_ms.total} ms</b></div>
                </div>
                <div className="fb">
                  <span style={{ color: "var(--muted)", fontSize: ".88rem" }}>Was this useful?</span>
                  <button className={result.feedback === 1 ? "on" : ""} onClick={() => rate(1)} aria-label="Thumbs up">👍</button>
                  <button className={result.feedback === -1 ? "on" : ""} onClick={() => rate(-1)} aria-label="Thumbs down">👎</button>
                </div>
                <p className="disclaimer">This advice is generated automatically by rules and is subjective. Treat it as optional inspiration.</p>
              </div>
            )}
          </section>
        </div>

        {/* ---------------- history ---------------- */}
        <div className="hist-head">
          <h2>Scan history</h2>
          <div className="row">
            <input className="input" style={{ width: 200 }} placeholder="Search colour, garment…" value={q} onChange={(e) => setQ(e.target.value)} />
            <select className="input" style={{ width: 150 }} value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="Filter occasion">
              <option value="">All occasions</option>
              {OCCASIONS.map((o) => <option key={o} value={o}>{o}</option>)}
            </select>
            <button className="btn ghost sm" onClick={() => api.download("json").catch((e) => setError(e.message))}>Export JSON</button>
            <button className="btn ghost sm" onClick={() => api.download("csv").catch((e) => setError(e.message))}>Export CSV</button>
          </div>
        </div>
        <div className="grid-hist">
          {history === null && [0, 1, 2, 3].map((i) => <div className="skeleton" key={i} />)}
          {history?.length === 0 && <div className="empty">No scans yet. Upload your first outfit above ✨</div>}
          {history?.map((s, i) => (
            <div key={s.id} className="card h-card reveal" style={{ "--i": Math.min(i, 8) }} onClick={() => openScan(s)}>
              <HistoryThumb scan={s} />
              <div className="meta">
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <span className="badge">{s.occasion}</span>
                  <button className="btn danger sm" onClick={(e) => del(e, s.id)} aria-label="Delete scan">🗑</button>
                </div>
                <div className="dots">{s.detections.map((d, k) => <i key={k} style={{ background: d.hex }} title={`${d.colour === "unknown" ? "" : d.colour + " "}${d.name || d.label}`} />)}</div>
                <p>{s.advice}</p>
              </div>
            </div>
          ))}
        </div>
        <div style={{ textAlign: "center", paddingBottom: 50 }}>
          <button className="btn danger sm" onClick={deleteAccount}>Delete my account and data</button>
        </div>
      </main>
      {toast && <div className="toast">{toast}</div>}
    </>
  );
}
