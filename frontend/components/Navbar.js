import Link from "next/link";

export function Logo() {
  return (
    <Link href="/" className="brand">
      <div className="logo">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3" />
          <path d="M9 9l3-2 3 2-1 2v5h-4v-5z" />
        </svg>
      </div>
      <span>Style<b>Lens</b> AI</span>
    </Link>
  );
}

export default function Navbar({ children }) {
  return (
    <nav className="nav">
      <div className="container nav-inner">
        <Logo />
        <div className="nav-links">{children}</div>
      </div>
    </nav>
  );
}
