import Link from "next/link";
import Navbar from "../components/Navbar";

const FEATURES = [
  { ic: "🎯", t: "Garment detection", d: "A YOLOv8n detector, fine-tuned on the Fashionpedia dataset, finds garments and draws a bounding box around each one." },
  { ic: "🎨", t: "Colour grounding", d: "Dominant colours are measured with LAB k-means and named with CIEDE2000, never guessed by the language model." },
  { ic: "✨", t: "Styling report", d: "Simple, transparent rules turn the detected garments and their colours into advice on colour harmony, occasion fit and accessories." },
  { ic: "🔒", t: "Private by design", d: "JWT auth, bcrypt hashing, per-user data isolation, and one-click deletion of scans or your account." },
];

export default function Home() {
  return (
    <>
      <Navbar>
        <Link href="/auth" className="btn ghost sm">Sign in</Link>
        <Link href="/auth?mode=register" className="btn sm">Get started</Link>
      </Navbar>
      <main className="container">
        <section className="hero">
          <div>
            <span className="badge reveal" style={{ "--i": 0 }}>● Computer Vision + NLP pipeline</span>
            <h1 className="reveal" style={{ "--i": 1 }}>
              Your outfit, <span className="grad">understood</span> by AI.
            </h1>
            <p className="lead reveal" style={{ "--i": 2 }}>
              Upload one photo. StyleLens detects each garment, measures its colour and writes personalised styling advice, all on free, open-source infrastructure.
            </p>
            <div className="cta reveal" style={{ "--i": 3 }}>
              <Link href="/auth?mode=register" className="btn">Analyse my outfit →</Link>
              <a href="#how" className="btn ghost">How it works</a>
            </div>
          </div>
          <div className="mock reveal" style={{ "--i": 2 }} aria-hidden="true">
            <div className="scanline" />
            <div className="fig f1" /><div className="fig f2" /><div className="fig f3" />
            <div className="box b1"><em>example</em></div>
            <div className="box b2"><em>light blue trousers · 88%</em></div>
            <div className="box b3"><em>white shoes · 81%</em></div>
          </div>
        </section>

        <section className="features">
          {FEATURES.map((f, i) => (
            <div key={f.t} className="card feature reveal" style={{ "--i": i + 3 }}>
              <div className="ic">{f.ic}</div>
              <h3>{f.t}</h3>
              <p>{f.d}</p>
            </div>
          ))}
        </section>

        <h2 className="section-title" id="how">How it works</h2>
        <section className="steps">
          {["Upload a photo", "Preprocess (letterbox to 512 px)", "Detect garments", "Extract colours", "Generate advice"].map((s) => (
            <div key={s} className="step">{s}</div>
          ))}
        </section>
      </main>
      <footer>StyleLens AI · Advice is generated automatically by rules and is subjective. Style is personal.</footer>
    </>
  );
}
