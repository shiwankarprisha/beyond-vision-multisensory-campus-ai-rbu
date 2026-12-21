import React, { useEffect, useState } from "react";
import { NavLink, Outlet, useNavigate } from "react-router-dom";
import {
  Activity,
  AudioLines,
  BarChart3,
  Bell,
  BrainCircuit,
  FileText,
  LayoutDashboard,
  Menu,
  Moon,
  Search,
  Settings,
  Sparkles,
  Sun,
  LogOut,
  User,
  Video,
  X,
} from "lucide-react";
import { apiGet } from "../lib/api";
import { useAuth } from "../context/AuthContext";

const NAV_ITEMS = [
  { to: "/dashboard", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/dashboard/audio", label: "Audio Intelligence", icon: AudioLines },
  { to: "/dashboard/video", label: "Video Intelligence", icon: Video },
  { to: "/dashboard/text", label: "Text Intelligence", icon: FileText },
  { to: "/dashboard/sensor", label: "Sensor Intelligence", icon: Activity },
  { to: "/dashboard/assistant", label: "Cross-Modal AI", icon: BrainCircuit, highlight: true },
  { to: "/dashboard/analytics", label: "Analytics & Reports", icon: BarChart3 },
  { to: "/dashboard/settings", label: "Settings", icon: Settings },
];

export function Layout({
  theme,
  toggleTheme,
}: {
  theme: "dark" | "light";
  toggleTheme: () => void;
}) {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<any | null>(null);
  const [searching, setSearching] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);
  const [recentActivity, setRecentActivity] = useState<any[]>([]);
  const [signingOut, setSigningOut] = useState(false);
  const [isNarrowScreen, setIsNarrowScreen] = useState(false);
  const navigate = useNavigate();
  const { user, logout } = useAuth();

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(max-width: 639px)");
    const sync = () => setIsNarrowScreen(mq.matches);
    sync();
    mq.addEventListener("change", sync);
    return () => mq.removeEventListener("change", sync);
  }, []);

  const handleLogout = async () => {
    setSigningOut(true);
    try {
      await logout();
      navigate("/login", { replace: true });
    } finally {
      setSigningOut(false);
    }
  };

  useEffect(() => {
    apiGet<any>("/api/overview")
      .then((d) => setRecentActivity(d.recent_activity || []))
      .catch(() => {});
  }, []);

  useEffect(() => {
    const q = searchQuery.trim();
    if (q.length < 2) {
      setSearchResults(null);
      return;
    }
    const timer = setTimeout(() => {
      setSearching(true);
      apiGet<any>(`/api/search?q=${encodeURIComponent(q)}`)
        .then((res) => setSearchResults(res))
        .catch(() => setSearchResults(null))
        .finally(() => setSearching(false));
    }, 320);
    return () => clearTimeout(timer);
  }, [searchQuery]);

  const SidebarBody = () => (
    <div className="flex h-full flex-col justify-between p-4">
      <div>
        <button
          onClick={() => navigate("/")}
          className="mb-6 flex w-full items-center gap-3 rounded-xl px-2 py-2 text-left transition hover:bg-white/5"
        >
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-violet-500 via-indigo-500 to-cyan-500 text-white shadow-lg shadow-violet-500/25">
            <Sparkles className="h-5 w-5" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-wide text-[var(--text-primary)]">
              BEYOND VISION
            </div>
            <div className="text-[11px] text-[var(--text-muted)]">
              Campus AI Platform
            </div>
          </div>
        </button>

        <nav className="space-y-1.5">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                onClick={() => setSidebarOpen(false)}
                className={({ isActive }) =>
                  `flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium transition-all ${
                    isActive
                      ? "bg-gradient-to-r from-violet-600/25 via-indigo-600/20 to-cyan-500/15 text-[var(--text-primary)] border border-violet-500/35 shadow-sm"
                      : item.highlight
                      ? "text-violet-300 hover:bg-violet-500/10 border border-transparent"
                      : "text-[var(--text-secondary)] hover:bg-white/5 hover:text-[var(--text-primary)] border border-transparent"
                  }`
                }
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
                {item.highlight && (
                  <span className="ml-auto rounded-full bg-violet-500/20 px-2 py-0.5 text-[10px] font-semibold text-violet-300">
                    CORE
                  </span>
                )}
              </NavLink>
            );
          })}
        </nav>
      </div>

      <div className="glass-card rounded-xl p-3.5">
        <div className="flex items-center gap-2 text-xs font-semibold text-[var(--text-primary)]">
          <span className="h-2 w-2 rounded-full bg-emerald-400 animate-pulse" />
          Four Senses Connected
        </div>
        <p className="mt-1 text-[11px] leading-relaxed text-[var(--text-muted)]">
          Audio, Video, Text, and IoT Sensor pipelines active on local FastAPI engine.
        </p>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bv-mesh-bg bv-grid-overlay flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:block w-68 shrink-0 border-r border-[var(--border-glass)] bg-[var(--bg-glass-strong)] backdrop-blur-xl sticky top-0 h-screen">
        <SidebarBody />
      </aside>

      {/* Mobile Sidebar */}
      {sidebarOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/60 backdrop-blur-sm"
            onClick={() => setSidebarOpen(false)}
          />
          <aside className="relative z-10 w-72 bg-[var(--bg-secondary)] border-r border-[var(--border-glass)] h-full">
            <button
              type="button"
              onClick={() => setSidebarOpen(false)}
              aria-label="Close navigation menu"
              className="absolute right-3 top-3 rounded-lg p-1.5 text-[var(--text-secondary)] hover:bg-white/10"
            >
              <X className="h-5 w-5" />
            </button>
            <SidebarBody />
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Navigation */}
        <header className="sticky top-0 z-30 border-b border-[var(--border-glass)] bg-[var(--bg-glass-strong)] backdrop-blur-xl px-3 sm:px-6 py-3">
          <div className="flex items-center justify-between gap-2 sm:gap-4">
            <div className="flex items-center gap-2 sm:gap-3 flex-1 min-w-0">
              <button
                type="button"
                onClick={() => setSidebarOpen(true)}
                aria-label="Open navigation menu"
                className="lg:hidden shrink-0 rounded-xl border border-[var(--border-glass)] p-2 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              >
                <Menu className="h-5 w-5" />
              </button>

              {/* Global Search */}
              <div className="relative w-full max-w-md min-w-0 flex-1">
                <Search className="pointer-events-none absolute left-2.5 sm:left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Escape") {
                      setSearchResults(null);
                      (e.currentTarget as HTMLInputElement).blur();
                    }
                  }}
                  aria-label="Global search across Audio, Video, Text & Sensor"
                  placeholder={
                    isNarrowScreen
                      ? "Search AI..."
                      : "Global search across Audio, Video, Text & Sensor..."
                  }
                  className="w-full min-w-0 rounded-xl border border-[var(--border-glass)] bg-white/5 pl-8 sm:pl-9 pr-8 py-2 text-xs sm:text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-violet-500/60 focus:outline-none"
                />
                {searchQuery && (
                  <button
                    type="button"
                    aria-label="Clear search query"
                    onClick={() => {
                      setSearchQuery("");
                      setSearchResults(null);
                    }}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                )}

                {searchResults && (() => {
                  const totalMatches =
                    (searchResults.audio?.length || 0) +
                    (searchResults.video?.length || 0) +
                    (searchResults.video_detections?.length || 0) +
                    (searchResults.text?.length || 0) +
                    (searchResults.sensor?.length || 0);
                  return (
                    <div
                      role="region"
                      aria-label="Global search results"
                      className="fixed left-3 right-3 top-[62px] sm:top-auto sm:absolute sm:left-0 sm:right-0 sm:mt-2 max-h-96 overflow-y-auto rounded-2xl border border-[var(--border-glow)] bg-[var(--bg-secondary)] p-3 shadow-2xl z-50 space-y-3"
                    >
                      <div className="flex items-center justify-between gap-2 text-xs text-[var(--text-muted)]">
                        <span className="truncate">
                          {searching
                            ? "Searching..."
                            : `${totalMatches} match(es) for "${searchResults.query}"`}
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            navigate("/dashboard/assistant", {
                              state: { initialQuery: searchResults.query },
                            });
                            setSearchResults(null);
                          }}
                          className="shrink-0 text-violet-400 hover:underline font-medium"
                        >
                          Ask Cross-Modal AI →
                        </button>
                      </div>

                      {totalMatches === 0 && !searching && (
                        <div className="rounded-lg border border-[var(--border-glass)] bg-white/5 p-3 text-xs text-[var(--text-secondary)]">
                          No sufficiently relevant matches found across Audio, Video, Text, or Sensor datasets.
                        </div>
                      )}

                      {searchResults.audio?.length > 0 && (
                        <div>
                          <div className="flex items-center justify-between text-[11px] font-semibold uppercase text-cyan-400 mb-1">
                            <span>Audio Intelligence</span>
                            <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-[10px] font-medium normal-case">
                              Transcript
                            </span>
                          </div>
                          {searchResults.audio.map((a: any, i: number) => (
                            <button
                              type="button"
                              key={i}
                              onClick={() => {
                                navigate("/dashboard/audio");
                                setSearchResults(null);
                              }}
                              className="block w-full rounded-lg p-2 text-left text-xs hover:bg-white/5"
                            >
                              <span className="font-semibold text-[var(--text-primary)]">
                                {a.recording_id} [{a.time}]
                              </span>{" "}
                              <span className="text-[var(--text-secondary)]">
                                {a.text?.slice(0, 110)}...
                              </span>
                            </button>
                          ))}
                        </div>
                      )}

                      {searchResults.video?.length > 0 && (
                        <div>
                          <div className="flex items-center justify-between text-[11px] font-semibold uppercase text-blue-400 mb-1">
                            <span>Lecture Videos</span>
                            <span className="rounded bg-blue-500/15 px-1.5 py-0.5 text-[10px] font-medium normal-case">
                              Transcript
                            </span>
                          </div>
                          {searchResults.video.map((v: any, i: number) => (
                            <button
                              type="button"
                              key={i}
                              onClick={() => {
                                navigate("/dashboard/video");
                                setSearchResults(null);
                              }}
                              className="block w-full rounded-lg p-2 text-left text-xs hover:bg-white/5"
                            >
                              <span className="font-semibold text-[var(--text-primary)]">
                                {v.lecture} [{v.time_range}]
                              </span>{" "}
                              <span className="text-[var(--text-secondary)]">
                                {v.text?.slice(0, 110)}...
                              </span>
                            </button>
                          ))}
                        </div>
                      )}

                      {searchResults.video_detections?.length > 0 && (
                        <div>
                          <div className="flex items-center justify-between text-[11px] font-semibold uppercase text-amber-400 mb-1">
                            <span>Video Object &amp; PPE Detections</span>
                            <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium normal-case">
                              Video Detection
                            </span>
                          </div>
                          {searchResults.video_detections.map((vd: any, i: number) => (
                            <button
                              type="button"
                              key={i}
                              onClick={() => {
                                navigate("/dashboard/video");
                                setSearchResults(null);
                              }}
                              className="block w-full rounded-lg p-2 text-left text-xs hover:bg-white/5"
                            >
                              <div className="font-semibold text-[var(--text-primary)]">
                                {vd.model_type === "ppe" ? "Lab PPE YOLOv11n" : "Sports YOLOv11n"} · {vd.source} ({vd.frame_range})
                              </div>
                              <div className="text-[var(--text-secondary)]">
                                {vd.excerpt?.slice(0, 130)}
                                {(vd.excerpt?.length || 0) > 130 ? "..." : ""}
                              </div>
                            </button>
                          ))}
                        </div>
                      )}

                      {searchResults.text?.length > 0 && (
                        <div>
                          <div className="flex items-center justify-between text-[11px] font-semibold uppercase text-violet-400 mb-1">
                            <span>Text Documents</span>
                            <span className="rounded bg-violet-500/15 px-1.5 py-0.5 text-[10px] font-medium normal-case">
                              Indexed Document
                            </span>
                          </div>
                          {searchResults.text.map((t: any, i: number) => (
                            <button
                              type="button"
                              key={i}
                              onClick={() => {
                                navigate("/dashboard/text");
                                setSearchResults(null);
                              }}
                              className="block w-full rounded-lg p-2 text-left text-xs hover:bg-white/5"
                            >
                              <span className="font-semibold text-[var(--text-primary)]">
                                {t.document_name} (p. {t.page_number})
                              </span>{" "}
                              <span className="text-[var(--text-secondary)]">
                                {t.excerpt?.slice(0, 110)}...
                              </span>
                            </button>
                          ))}
                        </div>
                      )}

                      {searchResults.sensor?.length > 0 && (
                        <div>
                          <div className="flex items-center justify-between text-[11px] font-semibold uppercase text-emerald-400 mb-1">
                            <span>Sensor / IoT Telemetry Archive</span>
                            <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium normal-case">
                              Dataset Statistic
                            </span>
                          </div>
                          {searchResults.sensor.map((s: any, i: number) => (
                            <button
                              type="button"
                              key={i}
                              onClick={() => {
                                navigate("/dashboard/sensor");
                                setSearchResults(null);
                              }}
                              className="block w-full rounded-lg p-2 text-left text-xs hover:bg-white/5"
                            >
                              <div className="font-semibold text-[var(--text-primary)]">
                                {s.source_label} ({s.source_locator})
                              </div>
                              <div className="text-[var(--text-secondary)]">{s.excerpt}</div>
                              <div className="text-[10px] text-[var(--text-muted)]">{s.scope_note}</div>
                            </button>
                          ))}
                        </div>
                      )}

                      {searchResults.provenance_note && (
                        <div className="border-t border-[var(--border-glass)] pt-2 text-[10px] text-[var(--text-muted)]">
                          {searchResults.provenance_note}
                        </div>
                      )}
                    </div>
                  );
                })()}
              </div>
            </div>

            <div className="flex items-center gap-1.5 sm:gap-2.5 shrink-0">
              {/* Notifications */}
              <div className="relative">
                <button
                  type="button"
                  onClick={() => setNotifOpen((v) => !v)}
                  className="relative rounded-xl border border-[var(--border-glass)] bg-white/5 p-2 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  title="Recent Activity"
                  aria-label="Recent Activity"
                >
                  <Bell className="h-4 w-4" />
                  {recentActivity.length > 0 && (
                    <span className="absolute right-1.5 top-1.5 h-2 w-2 rounded-full bg-violet-400" />
                  )}
                </button>
                {notifOpen && (
                  <div className="absolute right-0 mt-2 w-80 rounded-2xl border border-[var(--border-glow)] bg-[var(--bg-secondary)] p-3 shadow-2xl z-50">
                    <div className="mb-2 flex items-center justify-between text-xs font-semibold">
                      <span>Recent Pipeline Activity</span>
                      <button
                        onClick={() => setNotifOpen(false)}
                        className="text-[var(--text-muted)]"
                      >
                        Close
                      </button>
                    </div>
                    {recentActivity.length === 0 ? (
                      <p className="text-xs text-[var(--text-muted)] py-3">
                        No runtime jobs logged yet. Upload or query any module to see activity.
                      </p>
                    ) : (
                      <div className="max-h-64 space-y-2 overflow-y-auto">
                        {recentActivity.slice(0, 8).map((act) => (
                          <div
                            key={act.id}
                            className="rounded-lg border border-[var(--border-glass)] p-2 text-xs"
                          >
                            <div className="flex items-center justify-between">
                              <span className="font-semibold uppercase text-violet-400">
                                {act.modality}
                              </span>
                              <span className="text-[10px] text-[var(--text-muted)]">
                                {act.action}
                              </span>
                            </div>
                            <p className="mt-0.5 text-[var(--text-secondary)]">{act.detail}</p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Theme Toggle */}
              <button
                type="button"
                onClick={toggleTheme}
                className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-2 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
                aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              >
                {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
              </button>

              {/* Profile & Sign Out */}
              <div className="hidden sm:flex items-center gap-2 rounded-xl border border-[var(--border-glass)] bg-white/5 px-3 py-1.5">
                <div className="flex h-6 w-6 items-center justify-center rounded-full bg-gradient-to-br from-violet-500 to-cyan-500 text-white">
                  <User className="h-3.5 w-3.5" />
                </div>
                <span
                  className="max-w-[130px] truncate text-xs font-medium text-[var(--text-primary)]"
                  title={user?.email || user?.username || "RBU Campus AI"}
                >
                  {user?.username || user?.display_name || "RBU Campus AI"}
                </span>
              </div>
              <button
                type="button"
                onClick={handleLogout}
                disabled={signingOut}
                className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-glass)] bg-white/5 px-3 py-2 text-xs font-medium text-[var(--text-secondary)] hover:border-rose-500/40 hover:bg-rose-500/10 hover:text-rose-300 transition disabled:opacity-60"
                title="Sign out"
                aria-label="Sign out"
              >
                <LogOut className="h-3.5 w-3.5" />
                <span className="hidden md:inline">{signingOut ? "Signing out..." : "Sign Out"}</span>
              </button>
            </div>
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1440px] w-full mx-auto">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
