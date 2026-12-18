import { useEffect, useState } from "react";
import { Link, NavLink, Route, Routes } from "react-router-dom";

import Home from "./pages/Home";
import Predict from "./pages/Predict";
import Batch from "./pages/Batch";
import { API_URL, fetchHealth, type Health } from "./lib/api";

function ApiStatus() {
  const [health, setHealth] = useState<Health | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let alive = true;
    fetchHealth()
      .then((data) => alive && setHealth(data))
      .catch(() => alive && setFailed(true));
    return () => {
      alive = false;
    };
  }, []);

  const ok = health?.status === "ok";
  return (
    <div
      className="hidden shrink-0 items-center gap-2 text-[12px] text-muted sm:flex"
      title={`Backend ${API_URL}`}
    >
      <span className={`size-1.5 rounded-full ${ok ? "bg-[#15803D]" : "bg-[#B45309]"}`} />
      <span className="whitespace-nowrap tabular-nums">
        {ok ? `API online · ${health?.model_type}` : failed ? "API unreachable" : "Checking API…"}
      </span>
    </div>
  );
}

const navClass = ({ isActive }: { isActive: boolean }) =>
  `whitespace-nowrap rounded-md px-2 py-1.5 text-[13px] transition-colors sm:px-2.5 ${
    isActive ? "bg-navy-soft font-semibold text-navy" : "text-muted hover:bg-slate-100 hover:text-ink"
  }`;

export default function App() {
  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-20 border-b border-line bg-surface/95 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-[1180px] items-center justify-between gap-4 px-4 sm:px-6">
          <Link to="/" className="flex items-center gap-2.5">
            <span className="flex size-7 items-center justify-center rounded-md bg-navy text-[12px] font-bold text-white">
              FG
            </span>
            <span className="whitespace-nowrap text-[14px] font-semibold tracking-tight">FraudGuard AI</span>
            <span className="hidden border-l border-line pl-2.5 text-[11.5px] text-muted sm:block">
              SIU claim screening
            </span>
          </Link>

          <nav className="flex items-center gap-1">
            <NavLink to="/" end className={navClass}>
              Overview
            </NavLink>
            <NavLink to="/predict" className={navClass}>
              <span className="sm:hidden">Score</span>
              <span className="hidden sm:inline">Score a claim</span>
            </NavLink>
            <NavLink to="/batch" className={navClass}>
              Batch
            </NavLink>
          </nav>

          <ApiStatus />
        </div>
      </header>

      <main className="mx-auto max-w-[1180px] px-6 py-8">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/predict" element={<Predict />} />
          <Route path="/batch" element={<Batch />} />
        </Routes>
      </main>

      <footer className="mx-auto max-w-[1180px] px-6 pb-10 pt-2">
        <div className="flex flex-col gap-1 border-t border-line pt-4 text-[11.5px] text-muted">
          <p>Decision support only. A model score never closes a claim — an investigator reviews every high-risk case.</p>
          <p className="tabular-nums">
            Backend: {API_URL} · XGBoost pipeline · thresholds 0.35 / 0.65
          </p>
        </div>
      </footer>
    </div>
  );
}
