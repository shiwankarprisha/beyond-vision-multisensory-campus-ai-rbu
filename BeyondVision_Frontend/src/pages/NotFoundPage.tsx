import React from "react";
import { useNavigate } from "react-router-dom";
import { ArrowLeft, Home, LayoutDashboard, SearchX } from "lucide-react";
import { GlassCard } from "../components/UI";

export function NotFoundPage() {
  const navigate = useNavigate();

  return (
    <div className="min-h-screen bv-mesh-bg bv-grid-overlay flex items-center justify-center px-4 py-12">
      <GlassCard glow className="max-w-lg w-full text-center space-y-5 p-8">
        <div className="mx-auto flex h-16 w-16 items-center justify-center rounded-2xl bg-gradient-to-br from-violet-600 to-cyan-500 text-white shadow-lg">
          <SearchX className="h-8 w-8" />
        </div>
        <div className="space-y-2">
          <p className="text-xs font-bold uppercase tracking-widest text-violet-400">
            Error 404
          </p>
          <h1 className="text-2xl font-bold text-[var(--text-primary)] sm:text-3xl">
            Page Not Found
          </h1>
          <p className="text-sm text-[var(--text-secondary)]">
            The route you requested does not exist in Beyond Vision. Return to the home page or jump directly to the dashboard.
          </p>
        </div>

        <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
          <button
            onClick={() => navigate("/")}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-cyan-500 px-5 py-2.5 text-xs font-semibold text-white shadow-lg hover:brightness-110 transition cursor-pointer"
          >
            <Home className="h-4 w-4" />
            Return Home
          </button>
          <button
            onClick={() => navigate("/dashboard")}
            className="inline-flex items-center gap-2 rounded-xl border border-[var(--border-glass)] bg-white/5 px-5 py-2.5 text-xs font-semibold text-[var(--text-primary)] hover:border-violet-400/50 transition cursor-pointer"
          >
            <LayoutDashboard className="h-4 w-4" />
            Open Dashboard
          </button>
          <button
            onClick={() => navigate(-1)}
            className="inline-flex items-center gap-2 rounded-xl border border-[var(--border-glass)] bg-white/5 px-4 py-2.5 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition cursor-pointer"
          >
            <ArrowLeft className="h-4 w-4" />
            Go Back
          </button>
        </div>
      </GlassCard>
    </div>
  );
}
