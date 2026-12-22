"use client";
import { Suspense, useEffect, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import Link from "next/link";
import Navbar from "../../components/Navbar";
import { api, getSession, setSession } from "../../lib/api";

function AuthForm() {
  const router = useRouter();
  const params = useSearchParams();
  const [mode, setMode] = useState(params.get("mode") === "register" ? "register" : "login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => { if (getSession()) router.replace("/dashboard"); }, [router]);

  async function submit(e) {
    e.preventDefault();
    setError("");
    if (password.length < 8) return setError("Password must be at least 8 characters.");
    setBusy(true);
    try {
      const res = mode === "register" ? await api.register(email, password) : await api.login(email, password);
      setSession({ token: res.access_token, email: res.email });
      router.push("/dashboard");
    } catch (err) {
      setError(err.message);
      setBusy(false);
    }
  }

  return (
    <div className="auth-wrap">
      <form className="card auth-card reveal" onSubmit={submit}>
        <h2 style={{ marginBottom: 6 }}>{mode === "login" ? "Welcome back" : "Create your account"}</h2>
        <p style={{ color: "var(--muted)", marginBottom: 20, fontSize: ".92rem" }}>
          {mode === "login" ? "Sign in to see your scans." : "Start analysing outfits in seconds."}
        </p>
        <div className="tabs">
          <div className="pill" style={{ transform: mode === "login" ? "translateX(0)" : "translateX(100%)" }} />
          <button type="button" className={mode === "login" ? "on" : ""} onClick={() => { setMode("login"); setError(""); }}>Sign in</button>
          <button type="button" className={mode === "register" ? "on" : ""} onClick={() => { setMode("register"); setError(""); }}>Register</button>
        </div>
        <div className="field">
          <label htmlFor="email">Email</label>
          <input id="email" className="input" type="email" required autoComplete="email" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="you@example.com" />
        </div>
        <div className="field">
          <label htmlFor="pw">Password</label>
          <input id="pw" className="input" type="password" required minLength={8} autoComplete={mode === "login" ? "current-password" : "new-password"} value={password} onChange={(e) => setPassword(e.target.value)} placeholder="At least 8 characters" />
        </div>
        {error && <div className="error" key={error}>{error}</div>}
        <button className="btn" style={{ width: "100%" }} disabled={busy}>
          {busy ? <div className="spinner" /> : mode === "login" ? "Sign in" : "Create account"}
        </button>
      </form>
    </div>
  );
}

export default function AuthPage() {
  return (
    <>
      <Navbar><Link href="/" className="btn ghost sm">← Home</Link></Navbar>
      <Suspense fallback={null}><AuthForm /></Suspense>
    </>
  );
}
