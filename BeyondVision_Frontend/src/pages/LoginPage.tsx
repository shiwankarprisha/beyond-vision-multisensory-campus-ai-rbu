import React, { useState } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { motion } from "framer-motion";
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Eye,
  EyeOff,
  Loader2,
  Lock,
  Moon,
  ShieldCheck,
  Sparkles,
  Sun,
  User,
} from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { LoadingPanel } from "../components/UI";

export function LoginPage({
  theme,
  toggleTheme,
}: {
  theme: "dark" | "light";
  toggleTheme: () => void;
}) {
  const { user, loading: authLoading, login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const redirectTo = (location.state as { from?: string } | null)?.from || "/dashboard";

  const [identifier, setIdentifier] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [rememberMe, setRememberMe] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  if (authLoading) {
    return (
      <div className="min-h-screen bv-mesh-bg bv-grid-overlay flex items-center justify-center">
        <LoadingPanel label="Checking your Beyond Vision session..." />
      </div>
    );
  }

  if (user) {
    return <Navigate to={redirectTo} replace />;
  }

  const validate = (): string | null => {
    const trimmed = identifier.trim();
    if (!trimmed) return "Please enter your email address or username.";
    if (trimmed.includes("@") && !/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(trimmed)) {
      return "Please enter a valid email address (or enter your username without '@').";
    }
    if (!password) return "Please enter your password.";
    return null;
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (submitting) return;
    const validationError = validate();
    if (validationError) {
      setErrorMsg(validationError);
      return;
    }

    setSubmitting(true);
    setErrorMsg(null);
    try {
      await login(identifier.trim(), password, rememberMe);
      navigate(redirectTo, { replace: true });
    } catch (err: any) {
      setErrorMsg(err?.message || "Sign-in failed. Please try again.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen bv-mesh-bg bv-grid-overlay relative flex flex-col justify-between overflow-hidden bg-[#0B1220] text-[#F5F7FA]">
      {/* Subtle Ambient Glows */}
      <div className="pointer-events-none absolute -top-24 -left-24 h-80 w-80 rounded-full bg-[#35C6F4]/15 blur-3xl" />
      <div className="pointer-events-none absolute -bottom-24 -right-24 h-80 w-80 rounded-full bg-[#8B5CF6]/18 blur-3xl" />
      <div className="pointer-events-none absolute top-1/2 left-1/2 h-96 w-96 -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#00B8A9]/8 blur-3xl" />

      {/* Top Navigation */}
      <header className="relative z-10 mx-auto flex w-full max-w-6xl items-center justify-between px-4 sm:px-6 py-5">
        <Link
          to="/"
          className="inline-flex items-center gap-2 rounded-xl border border-[var(--border-glass)] bg-[var(--bg-glass)] px-3.5 py-2 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] backdrop-blur-md transition"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Back to Showcase
        </Link>

        <button
          type="button"
          onClick={toggleTheme}
          className="rounded-xl border border-[var(--border-glass)] bg-[var(--bg-glass)] p-2.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)] backdrop-blur-md transition cursor-pointer"
          title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
          aria-label="Toggle theme"
        >
          {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>
      </header>

      {/* Main Centered Login Card */}
      <main className="relative z-10 mx-auto flex w-full max-w-md flex-1 items-center justify-center px-4 py-6">
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.38 }}
          className="w-full rounded-3xl border border-[#35C6F4]/25 bg-[#14233B]/80 p-6 sm:p-8 shadow-2xl shadow-black/50 backdrop-blur-xl glass-card-glow"
        >
          {/* Brand Header */}
          <div className="flex flex-col items-center text-center mb-6">
            <motion.div
              animate={{
                boxShadow: [
                  "0 0 18px rgba(53,198,244,0.35)",
                  "0 0 34px rgba(0,184,169,0.55)",
                  "0 0 18px rgba(139,92,246,0.4)",
                ],
              }}
              transition={{ duration: 3.5, repeat: Infinity }}
              className="mb-3 flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-br from-[#8B5CF6] via-[#00B8A9] to-[#35C6F4] text-white shadow-lg"
            >
              <Sparkles className="h-7 w-7" />
            </motion.div>
            <div className="text-base font-extrabold tracking-[0.2em] text-[var(--text-primary)]">
              BEYOND VISION
            </div>
            <div className="mt-0.5 text-[11px] font-semibold tracking-[0.18em] text-[#35C6F4]">
              MULTI-SENSORY CAMPUS AI
            </div>
          </div>

          <div className="mb-6 text-center">
            <h1 className="text-2xl font-bold tracking-tight text-[var(--text-primary)]">
              Welcome Back
            </h1>
            <p className="mt-1 text-xs sm:text-sm text-[var(--text-secondary)]">
              Sign in to your intelligent campus workspace.
            </p>
          </div>

          {errorMsg && (
            <div
              id="login-error"
              role="alert"
              className="mb-5 flex items-start gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/12 px-3.5 py-3 text-xs text-rose-300"
            >
              <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
              <span>{errorMsg}</span>
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4" noValidate>
            <div>
              <label
                htmlFor="login-identifier"
                className="mb-1.5 block text-xs font-semibold text-[var(--text-secondary)]"
              >
                Email or Username
              </label>
              <div className="relative">
                <User className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[#35C6F4]" />
                <input
                  id="login-identifier"
                  type="text"
                  autoComplete="username"
                  aria-invalid={Boolean(errorMsg)}
                  aria-describedby={errorMsg ? "login-error" : undefined}
                  value={identifier}
                  onChange={(e) => {
                    setIdentifier(e.target.value);
                    if (errorMsg) setErrorMsg(null);
                  }}
                  placeholder="demo@beyondvision.ai or beyondvision"
                  className="w-full rounded-xl border border-[var(--border-glass)] bg-white/5 pl-10 pr-4 py-2.5 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[#35C6F4]/70 focus:outline-none transition"
                />
              </div>
            </div>

            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <label
                  htmlFor="login-password"
                  className="block text-xs font-semibold text-[var(--text-secondary)]"
                >
                  Password
                </label>
                <Link
                  to="/forgot-password"
                  className="text-xs font-medium text-[#35C6F4] hover:text-[#00B8A9] hover:underline transition"
                >
                  Forgot Password?
                </Link>
              </div>
              <div className="relative">
                <Lock className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[#8B5CF6]" />
                <input
                  id="login-password"
                  type={showPassword ? "text" : "password"}
                  autoComplete="current-password"
                  aria-invalid={Boolean(errorMsg)}
                  aria-describedby={errorMsg ? "login-error" : undefined}
                  value={password}
                  onChange={(e) => {
                    setPassword(e.target.value);
                    if (errorMsg) setErrorMsg(null);
                  }}
                  placeholder="Enter your password"
                  className="w-full rounded-xl border border-[var(--border-glass)] bg-white/5 pl-10 pr-11 py-2.5 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[#8B5CF6]/70 focus:outline-none transition"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((v) => !v)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 rounded-md p-1 text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
                  aria-label={showPassword ? "Hide password" : "Show password"}
                >
                  {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </div>

            <div className="flex items-center justify-between pt-1">
              <label className="inline-flex items-center gap-2 text-xs text-[var(--text-secondary)] cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={rememberMe}
                  onChange={(e) => setRememberMe(e.target.checked)}
                  className="h-4 w-4 rounded border-[var(--border-glass)] accent-[#00B8A9]"
                />
                Remember Me (7 days)
              </label>
            </div>

            <motion.button
              whileHover={{ scale: submitting ? 1 : 1.01 }}
              whileTap={{ scale: submitting ? 1 : 0.99 }}
              type="submit"
              disabled={submitting}
              className="mt-2 w-full inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#8B5CF6] via-[#00B8A9] to-[#35C6F4] px-5 py-3 text-sm font-semibold text-white shadow-lg shadow-[#00B8A9]/25 hover:brightness-110 disabled:opacity-60 transition cursor-pointer"
            >
              {submitting ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Signing In...
                </>
              ) : (
                <>
                  Sign In
                  <ArrowRight className="h-4 w-4" />
                </>
              )}
            </motion.button>
          </form>

          {/* Local Demo Account Reference (No hardcoded password in client bundle) */}
          <div className="mt-6 rounded-2xl border border-[#00B8A9]/30 bg-[#00B8A9]/10 p-3.5 text-xs space-y-2">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 font-semibold text-[#00B8A9]">
                <ShieldCheck className="h-4 w-4" />
                Local Demo Account
              </span>
              <button
                type="button"
                onClick={() => {
                  setIdentifier("demo@beyondvision.ai");
                  setErrorMsg(null);
                }}
                className="rounded-lg border border-[#35C6F4]/35 bg-[#35C6F4]/15 px-2.5 py-1 text-[11px] font-semibold text-[#35C6F4] hover:bg-[#35C6F4]/25 transition cursor-pointer"
              >
                Use Demo Email
              </button>
            </div>
            <div className="text-[11px] leading-relaxed text-[var(--text-secondary)]">
              Email: <code className="font-mono text-[var(--text-primary)]">demo@beyondvision.ai</code> · Username:{" "}
              <code className="font-mono text-[var(--text-primary)]">beyondvision</code>
              <br />
              Use your configured local demo password (verified securely via backend bcrypt hash).
            </div>
          </div>
        </motion.div>
      </main>

      <footer className="relative z-10 py-4 text-center text-[11px] text-[var(--text-muted)]">
        Beyond Vision — Protected Multi-Sensory Campus Workspace
      </footer>
    </div>
  );
}
