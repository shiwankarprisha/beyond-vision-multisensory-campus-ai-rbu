import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import { motion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  AudioLines,
  BrainCircuit,
  ChevronDown,
  FileText,
  LogIn,
  Moon,
  Sparkles,
  Sun,
  Video,
} from "lucide-react";
import { useAuth } from "../context/AuthContext";

const NODES = [
  {
    id: "audio",
    label: "Audio",
    subtitle: "Whisper ASR & Q&A",
    route: "/dashboard/audio",
    icon: AudioLines,
    color: "from-cyan-400 to-blue-500",
    glow: "shadow-cyan-500/35 border-cyan-400/40",
    posClass: "top-4 left-4 sm:top-6 sm:left-6",
    lineEnd: { x: 110, y: 90 },
    desc: "16 kHz preprocessing, Whisper transcription, topic windows, timestamped Q&A, and WER evaluation.",
  },
  {
    id: "video",
    label: "Video",
    subtitle: "YOLOv11 & Lecture RAG",
    route: "/dashboard/video",
    icon: Video,
    color: "from-blue-400 to-indigo-500",
    glow: "shadow-blue-500/35 border-blue-400/40",
    posClass: "top-4 right-4 sm:top-6 sm:right-6",
    lineEnd: { x: 370, y: 90 },
    desc: "Custom YOLOv11n sports object detection (person, skateboard, sports_ball) & MIT lecture video indexing.",
  },
  {
    id: "text",
    label: "Text",
    subtitle: "FAISS & Grounded RAG",
    route: "/dashboard/text",
    icon: FileText,
    color: "from-violet-400 to-purple-600",
    glow: "shadow-violet-500/35 border-violet-400/40",
    posClass: "bottom-4 left-4 sm:bottom-6 sm:left-6",
    lineEnd: { x: 110, y: 350 },
    desc: "PyMuPDF extraction, BGE-small FAISS index (201+ chunks), Map-Reduce summaries & cross-doc reasoning.",
  },
  {
    id: "sensor",
    label: "Sensor",
    subtitle: "IoT Occupancy RF",
    route: "/dashboard/sensor",
    icon: Activity,
    color: "from-emerald-400 to-teal-500",
    glow: "shadow-emerald-500/35 border-emerald-400/40",
    posClass: "bottom-4 right-4 sm:bottom-6 sm:right-6",
    lineEnd: { x: 370, y: 350 },
    desc: "10,129 environmental readings (Temp, Light, Sound, CO2, PIR) with Random Forest occupancy & anomaly insights.",
  },
];

const PARTICLES = [
  { top: "12%", left: "18%", size: 4, delay: 0 },
  { top: "28%", left: "78%", size: 5, delay: 0.8 },
  { top: "68%", left: "14%", size: 3, delay: 1.4 },
  { top: "74%", left: "82%", size: 4, delay: 0.4 },
  { top: "42%", left: "48%", size: 3, delay: 1.9 },
  { top: "22%", left: "52%", size: 4, delay: 1.1 },
  { top: "84%", left: "44%", size: 5, delay: 0.6 },
  { top: "55%", left: "88%", size: 3, delay: 1.7 },
];

export function LandingPage({
  theme,
  toggleTheme,
}: {
  theme: "dark" | "light";
  toggleTheme: () => void;
}) {
  const navigate = useNavigate();
  const { user } = useAuth();
  const [activeNode, setActiveNode] = useState<string>("audio");
  const selected = NODES.find((n) => n.id === activeNode) || NODES[0];

  return (
    <div className="min-h-screen bv-mesh-bg bv-grid-overlay relative overflow-hidden">
      {/* Subtle ambient background particles */}
      <div className="pointer-events-none absolute inset-0 overflow-hidden">
        {PARTICLES.map((p, i) => (
          <motion.div
            key={i}
            style={{ top: p.top, left: p.left, width: p.size, height: p.size }}
            className="absolute rounded-full bg-violet-400/50 blur-[0.5px]"
            animate={{ y: [-10, 12, -10], opacity: [0.25, 0.8, 0.25] }}
            transition={{ duration: 4.5 + i * 0.4, repeat: Infinity, delay: p.delay }}
          />
        ))}
      </div>

      {/* Top Bar */}
      <header className="relative z-20 mx-auto flex max-w-7xl items-center justify-between px-6 py-5">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-violet-500 via-indigo-500 to-cyan-500 text-white shadow-lg shadow-violet-500/30">
            <Sparkles className="h-5 w-5" />
          </div>
          <span className="text-sm font-bold tracking-widest text-[var(--text-primary)]">
            BEYOND VISION
          </span>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={toggleTheme}
            className="rounded-xl border border-[var(--border-glass)] bg-[var(--bg-glass)] p-2.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)] backdrop-blur-md transition"
            title="Toggle theme"
          >
            {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
          <button
            onClick={() => navigate(user ? "/dashboard" : "/login")}
            className="inline-flex items-center gap-2 rounded-xl border border-cyan-500/35 bg-cyan-500/15 px-3.5 py-2 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/25 transition"
          >
            <LogIn className="h-4 w-4" />
            {user ? "Dashboard" : "Sign In"}
          </button>
          <button
            onClick={() => navigate("/dashboard/assistant")}
            className="hidden sm:inline-flex items-center gap-2 rounded-xl border border-violet-500/35 bg-violet-500/15 px-4 py-2 text-xs font-semibold text-violet-300 hover:bg-violet-500/25 transition"
          >
            <BrainCircuit className="h-4 w-4" />
            AI Assistant
          </button>
        </div>
      </header>

      {/* Hero Section */}
      <section className="relative z-10 mx-auto grid max-w-7xl grid-cols-1 items-center gap-12 px-6 pt-6 pb-20 lg:grid-cols-12 lg:pt-12">
        {/* Left Copy */}
        <motion.div
          initial={{ opacity: 0, x: -24 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.6 }}
          className="lg:col-span-6 space-y-6"
        >
          <div className="inline-flex items-center gap-2 rounded-full border border-violet-500/30 bg-violet-500/10 px-3.5 py-1.5 text-xs font-medium text-violet-300">
            <span className="h-2 w-2 rounded-full bg-cyan-400 animate-pulse" />
            Multi-Sensory Campus Intelligence Platform
          </div>

          <h1 className="bv-hero-title text-5xl font-extrabold tracking-tight sm:text-6xl lg:text-7xl bg-gradient-to-r from-white via-violet-200 to-cyan-300 bg-clip-text text-transparent">
            BEYOND VISION
          </h1>

          <p className="text-xl font-semibold text-violet-300 sm:text-2xl">
            "One Campus. Four Senses. Infinite Intelligence."
          </p>

          <p className="max-w-xl text-base leading-relaxed text-[var(--text-secondary)]">
            An intelligent multi-sensory platform that connects audio, video, text, and
            sensor data to transform campus information into actionable insights.
          </p>

          <div className="flex flex-wrap items-center gap-4 pt-2">
            <motion.button
              whileHover={{ scale: 1.03 }}
              whileTap={{ scale: 0.98 }}
              onClick={() => navigate("/dashboard")}
              className="inline-flex items-center gap-2.5 rounded-2xl bg-gradient-to-r from-violet-600 via-indigo-600 to-cyan-500 px-7 py-3.5 text-sm font-semibold text-white shadow-xl shadow-violet-600/30 hover:brightness-110 transition cursor-pointer"
            >
              Explore Intelligence
              <ArrowRight className="h-4 w-4" />
            </motion.button>

            <a
              href="#features"
              className="inline-flex items-center gap-2 rounded-2xl border border-[var(--border-glass)] bg-[var(--bg-glass)] px-6 py-3.5 text-sm font-semibold text-[var(--text-primary)] backdrop-blur-md hover:border-violet-400/50 transition"
            >
              Discover Features
              <ChevronDown className="h-4 w-4" />
            </a>
          </div>

          {/* Active Node Quick Preview */}
          <motion.div
            key={selected.id}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            className="glass-card rounded-2xl p-4 max-w-xl"
          >
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <div
                  className={`flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br ${selected.color} text-white`}
                >
                  <selected.icon className="h-4 w-4" />
                </div>
                <div>
                  <div className="text-sm font-semibold text-[var(--text-primary)]">
                    {selected.label} Intelligence — {selected.subtitle}
                  </div>
                </div>
              </div>
              <button
                onClick={() => navigate(selected.route)}
                className="text-xs font-semibold text-cyan-400 hover:underline shrink-0 cursor-pointer"
              >
                Open →
              </button>
            </div>
            <p className="mt-2 text-xs leading-relaxed text-[var(--text-secondary)]">
              {selected.desc}
            </p>
          </motion.div>
        </motion.div>

        {/* Right Hero Animation: Central AI Core + 4 Connected Modality Nodes */}
        <motion.div
          initial={{ opacity: 0, scale: 0.94 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.7, delay: 0.15 }}
          className="lg:col-span-6 flex items-center justify-center"
        >
          <div className="relative h-[430px] w-full max-w-[480px] rounded-3xl glass-card-glow p-4 overflow-hidden">
            {/* SVG Glowing Connection Lines & Traveling Data Pulses */}
            <svg
              viewBox="0 0 480 440"
              className="pointer-events-none absolute inset-0 h-full w-full"
            >
              <defs>
                <linearGradient id="bvBeam" x1="0%" y1="0%" x2="100%" y2="100%">
                  <stop offset="0%" stopColor="#06b6d4" stopOpacity="0.8" />
                  <stop offset="50%" stopColor="#8b5cf6" stopOpacity="0.9" />
                  <stop offset="100%" stopColor="#3b82f6" stopOpacity="0.8" />
                </linearGradient>
              </defs>

              {NODES.map((n, idx) => (
                <g key={n.id}>
                  <line
                    x1={240}
                    y1={220}
                    x2={n.lineEnd.x}
                    y2={n.lineEnd.y}
                    stroke="url(#bvBeam)"
                    strokeWidth={activeNode === n.id ? 2.5 : 1.5}
                    strokeDasharray="6 6"
                    opacity={activeNode === n.id ? 0.95 : 0.45}
                  />
                  {/* Traveling luminous pulse dot from node to core */}
                  <motion.circle
                    initial={{ cx: n.lineEnd.x, cy: n.lineEnd.y, opacity: 0 }}
                    r={activeNode === n.id ? 4.5 : 3}
                    fill="#38bdf8"
                    animate={{
                      cx: [n.lineEnd.x, 240],
                      cy: [n.lineEnd.y, 220],
                      opacity: [0, 1, 0],
                    }}
                    transition={{
                      duration: 2.2,
                      repeat: Infinity,
                      delay: idx * 0.55,
                      ease: "easeInOut",
                    }}
                  />
                </g>
              ))}
            </svg>

            {/* Rotating Outer & Inner Rings */}
            <motion.div
              animate={{ rotate: 360 }}
              transition={{ duration: 28, repeat: Infinity, ease: "linear" }}
              className="pointer-events-none absolute left-1/2 top-1/2 h-64 w-64 -translate-x-1/2 -translate-y-1/2 rounded-full border border-dashed border-violet-400/30"
            />
            <motion.div
              animate={{ rotate: -360 }}
              transition={{ duration: 20, repeat: Infinity, ease: "linear" }}
              className="pointer-events-none absolute left-1/2 top-1/2 h-44 w-44 -translate-x-1/2 -translate-y-1/2 rounded-full border border-cyan-400/25"
            />

            {/* Central Animated AI Core */}
            <motion.button
              onClick={() => navigate("/dashboard/assistant")}
              whileHover={{ scale: 1.07 }}
              animate={{
                boxShadow: [
                  "0 0 28px rgba(139,92,246,0.45)",
                  "0 0 55px rgba(6,182,212,0.65)",
                  "0 0 28px rgba(139,92,246,0.45)",
                ],
              }}
              transition={{ duration: 3, repeat: Infinity }}
              className="absolute left-1/2 top-1/2 z-20 flex h-28 w-28 -translate-x-1/2 -translate-y-1/2 flex-col items-center justify-center rounded-full border border-violet-300/40 bg-gradient-to-br from-violet-600/90 via-indigo-700/90 to-cyan-600/80 text-white backdrop-blur-xl cursor-pointer"
            >
              <BrainCircuit className="h-7 w-7 mb-1" />
              <span className="text-[10px] font-bold tracking-widest uppercase">
                AI Core
              </span>
              {/* Subtle animated waveform bars */}
              <div className="mt-1.5 flex items-end gap-0.5 h-3">
                {[0.4, 0.9, 0.6, 1, 0.5].map((h, i) => (
                  <motion.span
                    key={i}
                    className="w-1 rounded-full bg-cyan-300"
                    animate={{ height: ["25%", `${h * 100}%`, "30%"] }}
                    transition={{ duration: 1.1, repeat: Infinity, delay: i * 0.14 }}
                  />
                ))}
              </div>
            </motion.button>

            {/* Four Connected Modality Nodes */}
            {NODES.map((node, idx) => {
              const Icon = node.icon;
              const isSelected = activeNode === node.id;
              return (
                <motion.button
                  key={node.id}
                  initial={{ opacity: 0, scale: 0.7 }}
                  animate={{ opacity: 1, scale: 1, y: [0, idx % 2 === 0 ? -4 : 4, 0] }}
                  transition={{
                    opacity: { delay: 0.25 + idx * 0.1 },
                    y: { duration: 3.6 + idx * 0.3, repeat: Infinity, ease: "easeInOut" },
                  }}
                  onMouseEnter={() => setActiveNode(node.id)}
                  onClick={() => setActiveNode(node.id)}
                  className={`absolute ${node.posClass} z-20 flex items-center gap-2.5 rounded-2xl border px-3.5 py-2.5 backdrop-blur-xl transition-all cursor-pointer ${
                    isSelected
                      ? `bg-[var(--bg-glass-strong)] ${node.glow} shadow-lg scale-105`
                      : "bg-[var(--bg-glass)] border-[var(--border-glass)] hover:border-violet-400/40"
                  }`}
                >
                  <div
                    className={`flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br ${node.color} text-white shadow-md`}
                  >
                    <Icon className="h-4 w-4" />
                  </div>
                  <div className="text-left">
                    <div className="text-xs font-bold text-[var(--text-primary)]">
                      {node.label}
                    </div>
                    <div className="text-[10px] text-[var(--text-muted)]">
                      {node.subtitle}
                    </div>
                  </div>
                </motion.button>
              );
            })}
          </div>
        </motion.div>
      </section>

      {/* Discover Features Section */}
      <section id="features" className="relative z-10 mx-auto max-w-7xl px-6 pb-20">
        <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-widest text-violet-400">
              Platform Capabilities
            </p>
            <h2 className="mt-1 text-2xl font-bold sm:text-3xl text-[var(--text-primary)]">
              Four Integrated Intelligence Pipelines
            </h2>
          </div>
          <button
            onClick={() => navigate("/dashboard/assistant")}
            className="inline-flex items-center gap-2 rounded-xl border border-violet-500/40 bg-violet-500/15 px-4 py-2 text-xs font-semibold text-violet-300 hover:bg-violet-500/25 transition cursor-pointer"
          >
            <BrainCircuit className="h-4 w-4" />
            Launch Cross-Modal AI Assistant
          </button>
        </div>

        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {NODES.map((n, idx) => {
            const Icon = n.icon;
            return (
              <motion.div
                key={n.id}
                initial={{ opacity: 0, y: 18 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ delay: idx * 0.08 }}
                onClick={() => navigate(n.route)}
                className="glass-card rounded-2xl p-5 cursor-pointer transition-all hover:-translate-y-1 hover:border-violet-400/45"
              >
                <div
                  className={`mb-4 flex h-11 w-11 items-center justify-center rounded-xl bg-gradient-to-br ${n.color} text-white shadow-lg`}
                >
                  <Icon className="h-5 w-5" />
                </div>
                <h3 className="text-base font-bold text-[var(--text-primary)]">
                  {n.label} Intelligence
                </h3>
                <p className="mt-2 text-xs leading-relaxed text-[var(--text-secondary)]">
                  {n.desc}
                </p>
                <div className="mt-4 inline-flex items-center gap-1 text-xs font-semibold text-violet-400">
                  Open Module <ArrowRight className="h-3.5 w-3.5" />
                </div>
              </motion.div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
