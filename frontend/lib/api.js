const BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const KEY = "sl_session";

export function getSession() {
  if (typeof window === "undefined") return null;
  try { return JSON.parse(localStorage.getItem(KEY)); } catch { return null; }
}
export function setSession(s) { localStorage.setItem(KEY, JSON.stringify(s)); }
export function clearSession() { localStorage.removeItem(KEY); }

async function request(path, { method = "GET", body, form, raw, cache } = {}) {
  const s = getSession();
  const headers = {};
  if (s?.token) headers.Authorization = `Bearer ${s.token}`;
  if (body) headers["Content-Type"] = "application/json";
  let res;
  try {
    res = await fetch(`${BASE}${path}`, { method, headers, cache, body: form || (body ? JSON.stringify(body) : undefined) });
  } catch {
    throw new Error("Cannot reach the StyleLens API. Is the backend running?");
  }
  if (res.status === 401 && s) { clearSession(); if (typeof window !== "undefined") window.location.href = "/auth"; }
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const j = await res.json();
      msg = typeof j.detail === "string" ? j.detail : j.detail?.[0]?.msg || msg;
    } catch {}
    throw new Error(msg);
  }
  if (raw) return res;
  if (res.status === 204) return null;
  return res.json();
}

export const api = {
  register: (email, password) => request("/auth/register", { method: "POST", body: { email, password } }),
  login: (email, password) => request("/auth/login", { method: "POST", body: { email, password } }),
  health: () => request("/health"),
  models: () => request("/models"),
  detectorReport: () => request("/models/detector/report"),
  segmentationReport: () => request("/models/segmentation/report"),
  embeddingReport: () => request("/models/embeddings/report"),
  scan: (file, occasion) => {
    const f = new FormData();
    f.append("file", file);
    f.append("occasion", occasion);
    return request("/scans", { method: "POST", form: f });
  },
  list: (q = "", occasion = "") =>
    request(`/scans?q=${encodeURIComponent(q)}&occasion=${encodeURIComponent(occasion)}`),
  remove: (id) => request(`/scans/${id}`, { method: "DELETE" }),
  feedback: (id, rating) => request(`/scans/${id}/feedback`, { method: "POST", body: { rating } }),
  deleteAccount: () => request("/auth/me", { method: "DELETE" }),
  async imageUrl(id) {
    const res = await request(`/scans/${id}/image`, { raw: true, cache: "no-store" });   // a stale cached picture once showed the wrong photo for a scan
    return URL.createObjectURL(await res.blob());
  },
  async download(format) {
    const res = await request(`/scans/export?format=${format}`, { raw: true });
    const url = URL.createObjectURL(await res.blob());
    const a = document.createElement("a");
    a.href = url; a.download = `stylelens_history.${format}`; a.click();
    URL.revokeObjectURL(url);
  },
};
