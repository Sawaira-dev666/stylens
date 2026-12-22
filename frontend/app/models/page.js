"use client";
import { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import Navbar from "../../components/Navbar";
import { ClassBars, EmbeddingMetricsTable, LatencyCard, LineChart, MetricsTable, ModelStatusGrid, SegClassBars, SegMetricsTable } from "../../components/ModelReport";
import { api, clearSession, getSession } from "../../lib/api";

const LOSS_LINES = [
  { key: "train_box_loss", label: "train box", color: "#60a5fa" },
  { key: "val_box_loss", label: "val box", color: "#60a5fa", dash: "5 4" },
  { key: "train_cls_loss", label: "train class", color: "#22d3ee" },
  { key: "val_cls_loss", label: "val class", color: "#22d3ee", dash: "5 4" },
  { key: "train_dfl_loss", label: "train dfl", color: "#a78bfa" },
  { key: "val_dfl_loss", label: "val dfl", color: "#a78bfa", dash: "5 4" },
];
const METRIC_LINES = [
  { key: "mAP50", label: "mAP50", color: "#34d399" },
  { key: "mAP50_95", label: "mAP50-95", color: "#22d3ee" },
  { key: "precision", label: "precision", color: "#fbbf24" },
  { key: "recall", label: "recall", color: "#f87171" },
];

export default function ModelReportPage() {
  const router = useRouter();
  const [session, setSess] = useState(null);
  const [models, setModels] = useState(null);
  const [report, setReport] = useState(null);
  const [seg, setSeg] = useState(null);
  const [emb, setEmb] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    const s = getSession();
    if (!s) { router.replace("/auth"); return; }
    setSess(s);
    Promise.all([api.models(), api.detectorReport(), api.segmentationReport(), api.embeddingReport()])
      .then(([m, r, sg, em]) => { setModels(m); setReport(r); setSeg(sg); setEmb(em); })
      .catch((e) => setError(e.message));
  }, [router]);

  function logout() { clearSession(); router.replace("/auth"); }
  if (!session) return null;

  const ev = report?.evaluation;           // the evaluate_detector.py summary
  const splits = ev?.evaluation;           // { val: {...}, test: {...} }

  return (
    <>
      <Navbar>
        <Link href="/dashboard" className="btn ghost sm">Dashboard</Link>
        <span style={{ color: "var(--muted)", fontSize: ".88rem" }}>{session.email}</span>
        <button className="btn ghost sm" onClick={logout}>Sign out</button>
      </Navbar>
      <main className="container" style={{ paddingBottom: 60 }}>
        <h1 style={{ margin: "28px 0 6px" }}>Model report</h1>
        <p style={{ color: "var(--muted)", maxWidth: 760, marginBottom: 22 }}>
          Every number on this page was produced by a real run and read from its output files. Modules that do not exist
          are listed as not implemented. Nothing is simulated.
        </p>
        {error && <div className="error">{error}</div>}
        {!models && !error && <p style={{ color: "var(--muted)" }}>Loading…</p>}

        {models && (
          <section style={{ marginBottom: 34 }}>
            <h2 style={{ marginBottom: 12 }}>Module status</h2>
            <ModelStatusGrid models={models.models} />
          </section>
        )}

        {seg && (
          <section style={{ marginBottom: 34 }}>
            <h2 style={{ marginBottom: 6 }}>Garment segmentation (classical GrabCut baseline)</h2>
            {!seg.available && (
              <div className="card" style={{ padding: 20 }}>
                <p style={{ margin: 0, color: "var(--muted)" }}>Not yet evaluated. {seg.how_to_fill}</p>
              </div>
            )}
            {seg.available && (
              <>
                <p style={{ color: "var(--muted)", margin: "0 0 14px", fontSize: ".9rem" }}>
                  {seg.evaluation.n_instances} garments from {seg.evaluation.n_images_sampled} Fashionpedia validation images, scored against the dataset's
                  ground-truth masks. The yellow tick is the score of the trivial baseline "the whole box is the garment".
                </p>
                <div className="card" style={{ padding: 18, marginBottom: 14 }}><SegMetricsTable ev={seg.evaluation} /></div>
                <p style={{ color: "var(--muted)", fontSize: ".86rem", margin: "0 0 12px" }}>
                  GrabCut beats the plain box on {(seg.evaluation.win_rate_vs_box * 100).toFixed(0)}% of garments and fell back to the box on {(seg.evaluation.fallback_rate * 100).toFixed(0)}%.
                  Time per mask on this CPU: median {seg.evaluation.latency_ms_per_mask?.median} ms.
                </p>
                <div className="card" style={{ padding: 18, marginBottom: 14 }}><SegClassBars rows={seg.evaluation.per_class} /></div>
                <div className="card" style={{ padding: 18 }}>
                  <h3 style={{ marginTop: 0 }}>Notes and limits of this evaluation</h3>
                  <ul style={{ color: "var(--muted)", lineHeight: 1.6, margin: 0, paddingLeft: 20 }}>
                    {seg.evaluation.notes.map((n, i) => <li key={i}>{n}</li>)}
                  </ul>
                </div>
              </>
            )}
          </section>
        )}

        {emb && (
          <section style={{ marginBottom: 34 }}>
            <h2 style={{ marginBottom: 6 }}>Visual embeddings (pretrained, not fine-tuned)</h2>
            {!emb.available && (
              <div className="card" style={{ padding: 20 }}>
                <p style={{ margin: 0, color: "var(--muted)" }}>Not yet evaluated. {emb.how_to_fill}</p>
              </div>
            )}
            {emb.available && (() => {
              const e = emb.evaluation;
              const best = e.models.filter((m) => m.kind === "pretrained" && m.metrics).sort((a, b) => b.metrics["P@10"] - a.metrics["P@10"])[0];
              const perClass = best ? Object.entries(best.metrics.per_class).map(([c, v]) => ({ class: c, instances: v.n, mAP50_95: v["P@10"], reliable: v.n >= 30 })) : [];
              return (
                <>
                  <p style={{ color: "var(--muted)", margin: "0 0 14px", fontSize: ".9rem" }}>
                    {e.n_garments} garments in {e.n_classes} categories (Fashionpedia validation). Each garment is a query against all the others;
                    a result counts as relevant when it has the same category. This measures category-level visual similarity, not fine-grained fashion similarity.
                  </p>
                  <div className="card" style={{ padding: 18, marginBottom: 14 }}><EmbeddingMetricsTable ev={e} /></div>
                  {best && (
                    <>
                      <h3 style={{ margin: "18px 0 8px" }}>Per-class precision@10 ({best.display})</h3>
                      <div className="card" style={{ padding: 18, marginBottom: 14 }}><ClassBars rows={perClass} /></div>
                    </>
                  )}
                  <div className="card" style={{ padding: 18 }}>
                    <h3 style={{ marginTop: 0 }}>Notes and limits of this evaluation</h3>
                    <ul style={{ color: "var(--muted)", lineHeight: 1.6, margin: 0, paddingLeft: 20 }}>
                      {e.notes.map((n, i) => <li key={i}>{n}</li>)}
                    </ul>
                  </div>
                </>
              );
            })()}
          </section>
        )}

        {report && !report.available && (
          <section className="card" style={{ padding: 20, marginBottom: 30 }}>
            <h3 style={{ marginTop: 0 }}>Detector report not available yet</h3>
            <p style={{ color: "var(--muted)" }}>Missing: {report.missing_files.join(", ")}. {report.how_to_fill}</p>
          </section>
        )}

        {report?.available && (
          <>
            <section style={{ marginBottom: 34 }}>
              <h2 style={{ marginBottom: 6 }}>Garment detector (YOLOv8n)</h2>
              <p style={{ color: "var(--muted)", margin: "0 0 14px" }}>
                {report.epochs_completed} epochs completed · best validation mAP50-95 at epoch {report.best_epoch}
              </p>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: 16 }}>
                <div className="card" style={{ padding: 18 }}><LineChart title="Training and validation loss" rows={report.training_curve} lines={LOSS_LINES} /></div>
                <div className="card" style={{ padding: 18 }}><LineChart title="Validation metrics per epoch" rows={report.training_curve} lines={METRIC_LINES} /></div>
              </div>
            </section>

            <section style={{ marginBottom: 34 }}>
              <h2 style={{ marginBottom: 12 }}>Evaluation</h2>
              <div className="card" style={{ padding: 18 }}><MetricsTable splits={splits} /></div>
              <p style={{ color: "var(--muted)", fontSize: ".84rem", marginTop: 10 }}>
                Precision and recall are class averages at the confidence that maximises F1; F1 is derived from those two averages.
                mAP50-95 averages precision over IoU thresholds 0.50 to 0.95.
              </p>
            </section>

            <section style={{ marginBottom: 34 }}>
              <h2 style={{ marginBottom: 12 }}>Speed on this computer (CPU)</h2>
              <div className="card" style={{ padding: 18 }}>
                <LatencyCard lat={ev?.cpu_latency_batch1_end_to_end} weights={ev?.weights} env={ev?.environment} />
              </div>
            </section>

            <section style={{ marginBottom: 34 }}>
              <h2 style={{ marginBottom: 6 }}>Per-class results (test set, mAP50-95)</h2>
              <p style={{ color: "var(--muted)", margin: "0 0 12px", fontSize: ".86rem" }}>
                n = number of examples in the test set. Classes with fewer than 30 examples are greyed out: their scores are too noisy to judge.
              </p>
              <div className="card" style={{ padding: 18 }}>{splits?.test?.per_class && <ClassBars rows={splits.test.per_class} />}</div>
            </section>

            {ev?.notes && (
              <section className="card" style={{ padding: 18 }}>
                <h3 style={{ marginTop: 0 }}>Notes and limits of this evaluation</h3>
                <ul style={{ color: "var(--muted)", lineHeight: 1.6, margin: 0, paddingLeft: 20 }}>
                  {ev.notes.map((n, i) => <li key={i}>{n}</li>)}
                </ul>
              </section>
            )}
          </>
        )}
      </main>
    </>
  );
}
