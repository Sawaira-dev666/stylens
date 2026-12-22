// Presentational pieces for the Model Report page. They only draw data that the backend read from real run files.

const STATE_STYLE = {
  evaluated: { label: "Evaluated", color: "#34d399" },
  unevaluated: { label: "Not yet evaluated", color: "#fbbf24" },
  demo: { label: "Demo", color: "#fbbf24" },
  classical: { label: "Classical algorithm", color: "#60a5fa" },
  "rule-based": { label: "Rule-based", color: "#60a5fa" },
  disabled: { label: "Switched off", color: "#fbbf24" },
  pretrained: { label: "Pretrained · evaluated", color: "#2dd4bf" },
  "not-implemented": { label: "Not implemented", color: "#8fa6d1" },
};

const f3 = (v) => (typeof v === "number" ? v.toFixed(3) : "–");
const shortName = (n) => String(n).split(",")[0].trim();

export function ModelStatusGrid({ models }) {
  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(260px, 1fr))", gap: 14 }}>
      {models.map((m) => {
        const st = STATE_STYLE[m.state] || { label: m.state, color: "#8fa6d1" };
        return (
          <div key={m.id} className="card" style={{ padding: 18, opacity: m.state === "not-implemented" ? 0.75 : 1 }}>
            <div style={{ display: "flex", justifyContent: "space-between", gap: 8, alignItems: "flex-start" }}>
              <h3 style={{ margin: 0, fontSize: "1.02rem" }}>{m.name}</h3>
              <span style={{ fontSize: ".74rem", fontWeight: 700, color: st.color, border: `1px solid ${st.color}`, borderRadius: 999, padding: "2px 9px", whiteSpace: "nowrap" }}>
                {st.label}
              </span>
            </div>
            {m.state !== "not-implemented" && (
              <p style={{ margin: "6px 0 8px", color: "var(--blue-300)", fontSize: ".88rem" }}>
                {m.model}{m.deep_learning ? " · deep learning" : ""}
              </p>
            )}
            <p style={{ margin: 0, color: "var(--muted)", fontSize: ".86rem", lineHeight: 1.5 }}>{m.status}</p>
          </div>
        );
      })}
    </div>
  );
}

export function LineChart({ title, rows, lines }) {
  const W = 520, H = 244, P = { l: 46, r: 12, t: 12, b: 44 };
  const vals = rows.flatMap((r) => lines.map((l) => r[l.key]).filter((v) => typeof v === "number"));
  if (!rows.length || !vals.length) return <p style={{ color: "var(--muted)" }}>No data.</p>;
  const xs = rows.map((r) => r.epoch);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const y0 = Math.min(0, ...vals);
  let y1 = Math.max(...vals) * 1.08;
  if (y1 <= y0) y1 = y0 + 1;
  const sx = (x) => P.l + ((x - x0) / Math.max(1, x1 - x0)) * (W - P.l - P.r);
  const sy = (y) => H - P.b - ((y - y0) / (y1 - y0)) * (H - P.t - P.b);
  const yTicks = [0, 1, 2, 3, 4].map((i) => y0 + ((y1 - y0) * i) / 4);
  const xTicks = Array.from(new Set([x0, Math.round((x0 + x1) / 2), x1]));
  const path = (key) =>
    rows.filter((r) => typeof r[key] === "number").map((r, i) => `${i ? "L" : "M"}${sx(r.epoch).toFixed(1)} ${sy(r[key]).toFixed(1)}`).join(" ");
  return (
    <div>
      <h4 style={{ margin: "0 0 8px" }}>{title}</h4>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={title}>
        {yTicks.map((t, i) => (
          <g key={i}>
            <line x1={P.l} x2={W - P.r} y1={sy(t)} y2={sy(t)} stroke="rgba(143,166,209,.18)" />
            <text x={P.l - 6} y={sy(t) + 4} textAnchor="end" fontSize="11" fill="#8fa6d1">{t.toFixed(2)}</text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={t} x={sx(t)} y={H - 26} textAnchor="middle" fontSize="11" fill="#8fa6d1">{t}</text>
        ))}
        <text x={(P.l + W - P.r) / 2} y={H - 8} textAnchor="middle" fontSize="10" fill="#8fa6d1">epoch</text>
        {lines.map((l) => (
          <path key={l.key} d={path(l.key)} fill="none" stroke={l.color} strokeWidth="2" strokeDasharray={l.dash || undefined} />
        ))}
      </svg>
      <div style={{ display: "flex", gap: 14, flexWrap: "wrap", fontSize: ".82rem", color: "var(--muted)" }}>
        {lines.map((l) => (
          <span key={l.key}><i style={{ display: "inline-block", width: 10, height: 10, borderRadius: 2, background: l.color, marginRight: 6 }} />{l.label}</span>
        ))}
      </div>
    </div>
  );
}

export function MetricsTable({ splits }) {
  const cols = [["precision", "Precision"], ["recall", "Recall"], ["f1_from_mean_p_r", "F1"], ["mAP50", "mAP50"], ["mAP50_95", "mAP50-95"]];
  const th = { textAlign: "right", padding: "8px 12px", color: "var(--muted)", fontWeight: 600, fontSize: ".84rem" };
  const td = { textAlign: "right", padding: "8px 12px", borderTop: "1px solid var(--border)" };
  return (
    <div style={{ overflowX: "auto" }}>
      <table style={{ width: "100%", borderCollapse: "collapse" }}>
        <thead>
          <tr><th style={{ ...th, textAlign: "left" }}>Split</th>{cols.map(([, h]) => <th key={h} style={th}>{h}</th>)}</tr>
        </thead>
        <tbody>
          {[["val", "Validation (official split)"], ["test", "Test (held-out)"]].map(([k, label]) =>
            splits?.[k] ? (
              <tr key={k}>
                <td style={{ ...td, textAlign: "left" }}>{label}</td>
                {cols.map(([key]) => <td key={key} style={td}>{f3(splits[k][key])}</td>)}
              </tr>
            ) : null
          )}
        </tbody>
      </table>
    </div>
  );
}

export function LatencyCard({ lat, weights, env }) {
  const items = lat
    ? [["Median", `${lat.median_ms} ms`], ["Mean", `${lat.mean_ms} ms`], ["P95", `${lat.p95_ms} ms`], ["Throughput", `${lat.fps_from_median} FPS`], ["Images timed", lat.n_images]]
    : [];
  if (weights) items.push(["Model size", `${weights.size_mb} MB`]);
  return (
    <div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(120px, 1fr))", gap: 12 }}>
        {items.map(([k, v]) => (
          <div key={k}><div style={{ color: "var(--muted)", fontSize: ".8rem" }}>{k}</div><div style={{ fontSize: "1.25rem", fontWeight: 700 }}>{v}</div></div>
        ))}
      </div>
      {env && <p style={{ color: "var(--muted)", fontSize: ".82rem", marginTop: 10 }}>Measured on: {env.device}, batch size 1, Ultralytics {env.ultralytics}, PyTorch {env.torch}.</p>}
    </div>
  );
}

export function ClassBars({ rows }) {
  const sorted = [...rows].sort((a, b) => (b.mAP50_95 ?? -1) - (a.mAP50_95 ?? -1));
  return (
    <div>
      {sorted.map((r) => (
        <div key={r.class} style={{ display: "grid", gridTemplateColumns: "150px 1fr 120px", gap: 10, alignItems: "center", margin: "6px 0", opacity: r.reliable ? 1 : 0.55 }}>
          <span style={{ fontSize: ".86rem" }}>{shortName(r.class)}</span>
          <div style={{ background: "rgba(96,165,250,.12)", borderRadius: 6, height: 12 }}>
            <div style={{ width: `${Math.max(0, (r.mAP50_95 || 0) * 100)}%`, height: "100%", borderRadius: 6, background: r.reliable ? "linear-gradient(90deg,#3b82f6,#22d3ee)" : "#8fa6d1" }} />
          </div>
          <span style={{ fontSize: ".82rem", color: "var(--muted)" }}>
            {f3(r.mAP50_95)} · n={r.instances}{r.reliable ? "" : " ⚠ too few"}
          </span>
        </div>
      ))}
    </div>
  );
}

export function SegMetricsTable({ ev }) {
  const cols = [["mean_iou", "Mean IoU"], ["median_iou", "Median IoU"], ["mean_dice", "Dice"], ["mean_precision", "Precision"], ["mean_recall", "Recall"], ["share_iou_ge_0_5", "IoU ≥ 0.5"]];
  const th = { textAlign: "right", padding: "8px 12px", color: "var(--muted)", fontWeight: 600, fontSize: ".84rem" };
  const td = { textAlign: "right", padding: "8px 12px", borderTop: "1px solid var(--border)" };
  return (
    <div style={{ overflowX: "auto" }}>
      <table style={{ width: "100%", borderCollapse: "collapse" }}>
        <thead>
          <tr><th style={{ ...th, textAlign: "left" }}>Method</th>{cols.map(([, h]) => <th key={h} style={th}>{h}</th>)}</tr>
        </thead>
        <tbody>
          {[["grabcut", "GrabCut (classical)"], ["box_baseline", "Whole box (baseline)"]].map(([k, label]) => (
            <tr key={k}>
              <td style={{ ...td, textAlign: "left" }}>{label}</td>
              {cols.map(([key]) => <td key={key} style={td}>{f3(ev[k]?.[key])}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function SegClassBars({ rows }) {
  const sorted = [...rows].sort((a, b) => b.instances - a.instances);
  return (
    <div>
      {sorted.map((r) => (
        <div key={r.class} style={{ display: "grid", gridTemplateColumns: "150px 1fr 190px", gap: 10, alignItems: "center", margin: "6px 0", opacity: r.reliable ? 1 : 0.55 }}>
          <span style={{ fontSize: ".86rem" }}>{shortName(r.class)}</span>
          <div style={{ position: "relative", background: "rgba(96,165,250,.12)", borderRadius: 6, height: 12 }}>
            <div style={{ width: `${Math.max(0, r.grabcut_iou * 100)}%`, height: "100%", borderRadius: 6, background: r.reliable ? "linear-gradient(90deg,#3b82f6,#22d3ee)" : "#8fa6d1" }} />
            <div title="whole-box baseline" style={{ position: "absolute", left: `${Math.max(0, r.box_iou * 100)}%`, top: -3, width: 2, height: 18, background: "#fbbf24" }} />
          </div>
          <span style={{ fontSize: ".82rem", color: "var(--muted)" }}>
            {f3(r.grabcut_iou)} vs box {f3(r.box_iou)} · n={r.instances}{r.reliable ? "" : " ⚠"}
          </span>
        </div>
      ))}
    </div>
  );
}

export function EmbeddingMetricsTable({ ev }) {
  const th = { textAlign: "right", padding: "8px 10px", color: "var(--muted)", fontWeight: 600, fontSize: ".82rem", whiteSpace: "nowrap" };
  const td = { textAlign: "right", padding: "8px 10px", borderTop: "1px solid var(--border)", whiteSpace: "nowrap" };
  const cols = [["P@1", "P@1"], ["P@5", "P@5"], ["P@10", "P@10"], ["R@10", "R@10"], ["MAP@10", "MAP@10"], ["NDCG@10", "NDCG@10"], ["MRR", "MRR"]];
  return (
    <div style={{ overflowX: "auto" }}>
      <table style={{ width: "100%", borderCollapse: "collapse" }}>
        <thead>
          <tr>
            <th style={{ ...th, textAlign: "left" }}>Model</th>
            {cols.map(([, h]) => <th key={h} style={th}>{h}</th>)}
            <th style={th}>Time / image (batch 1)</th>
          </tr>
        </thead>
        <tbody>
          {ev.models.map((m) => (
            <tr key={m.key} style={{ opacity: m.kind === "baseline" ? 0.8 : 1 }}>
              <td style={{ ...td, textAlign: "left", fontStyle: m.kind === "baseline" ? "italic" : "normal" }}>{m.display}</td>
              {m.error ? (
                <td style={{ ...td, textAlign: "left", color: "#fbbf24", whiteSpace: "normal" }} colSpan={cols.length + 1}>Not evaluated: {m.error}</td>
              ) : (
                <>
                  {cols.map(([key]) => <td key={key} style={td}>{f3(m.metrics?.[key])}</td>)}
                  <td style={td}>{m.embed_batch1 ? `${m.embed_batch1.median_ms} ms` : "–"}</td>
                </>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
