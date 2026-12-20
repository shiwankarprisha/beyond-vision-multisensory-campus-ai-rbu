import React, { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import {
  AlertCircle,
  ArrowLeft,
  Check,
  CheckCircle2,
  Copy,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  Lock,
  Mail,
  Moon,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Sun,
} from "lucide-react";
import { apiPost } from "../lib/api";

type Stage = "identify" | "otp" | "reset" | "success";

function evaluatePasswordStrength(pw: string) {
  const checks = [
    { label: "At least 8 characters", ok: pw.length >= 8 },
    { label: "Uppercase letter", ok: /[A-Z]/.test(pw) },
    { label: "Lowercase letter", ok: /[a-z]/.test(pw) },
    { label: "Number", ok: /[0-9]/.test(pw) },
    { label: "Special character", ok: /[^A-Za-z0-9]/.test(pw) },
  ];
  const score = checks.filter((c) => c.ok).length;
  const label =
    score <= 2 ? "Weak" : score === 3 ? "Fair" : score === 4 ? "Good" : "Strong";
  return { checks, score, label };
}

export function ForgotPasswordPage({
  theme,
  toggleTheme,
}: {
  theme: "dark" | "light";
  toggleTheme: () => void;
}) {
  const [stage, setStage] = useState<Stage>("identify");
  const [email, setEmail] = useState("");
  const [infoMsg, setInfoMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  // Demo OTP state (populated only when backend DEMO_OTP_MODE=true)
  const [demoMode, setDemoMode] = useState(false);
  const [demoNotice, setDemoNotice] = useState<string | null>(null);
  const [demoOtp, setDemoOtp] = useState<string | null>(null);
  const [copiedOtp, setCopiedOtp] = useState(false);

  // Stage 2: 6-digit OTP boxes + resend timer
  const [otpDigits, setOtpDigits] = useState<string[]>(["", "", "", "", "", ""]);
  const [cooldown, setCooldown] = useState(0);
  const otpRefs = useRef<Array<HTMLInputElement | null>>([]);

  // Stage 3: Reset Password
  const [resetToken, setResetToken] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showNewPw, setShowNewPw] = useState(false);
  const [showConfirmPw, setShowConfirmPw] = useState(false);

  useEffect(() => {
    if (cooldown <= 0) return;
    const t = setInterval(() => {
      setCooldown((c) => (c > 0 ? c - 1 : 0));
    }, 1000);
    return () => clearInterval(t);
  }, [cooldown]);

  const otpValue = otpDigits.join("");
  const strength = evaluatePasswordStrength(newPassword);

  const handleRequestOtp = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (loading) return;
    const cleaned = email.trim().toLowerCase();
    if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(cleaned)) {
      setErrorMsg("Please enter a valid email address.");
      return;
    }

    setLoading(true);
    setErrorMsg(null);
    setInfoMsg(null);
    try {
      const res = await apiPost<{
        message: string;
        demo_mode: boolean;
        demo_notice?: string | null;
        demo_otp?: string | null;
        resend_cooldown_seconds: number;
      }>("/api/auth/forgot-password", { email: cleaned });

      setEmail(cleaned);
      setInfoMsg(res.message);
      setDemoMode(Boolean(res.demo_mode));
      setDemoNotice(res.demo_notice || null);
      setDemoOtp(res.demo_otp || null);
      setOtpDigits(["", "", "", "", "", ""]);
      setCooldown(res.resend_cooldown_seconds || 30);
      setStage("otp");
      setTimeout(() => otpRefs.current[0]?.focus(), 80);
    } catch (err: any) {
      setErrorMsg(err?.message || "Unable to initiate password recovery.");
    } finally {
      setLoading(false);
    }
  };

  const handleOtpChange = (index: number, raw: string) => {
    const digitsOnly = raw.replace(/\D/g, "");
    if (!digitsOnly) {
      const next = [...otpDigits];
      next[index] = "";
      setOtpDigits(next);
      return;
    }
    // Support pasting full 6-digit code
    if (digitsOnly.length > 1) {
      const next = [...otpDigits];
      for (let i = 0; i < 6; i++) {
        next[i] = digitsOnly[i] || "";
      }
      setOtpDigits(next);
      const focusIdx = Math.min(digitsOnly.length, 5);
      otpRefs.current[focusIdx]?.focus();
      setErrorMsg(null);
      return;
    }

    const next = [...otpDigits];
    next[index] = digitsOnly[0];
    setOtpDigits(next);
    setErrorMsg(null);
    if (index < 5) {
      otpRefs.current[index + 1]?.focus();
    }
  };

  const handleOtpKeyDown = (index: number, e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Backspace" && !otpDigits[index] && index > 0) {
      otpRefs.current[index - 1]?.focus();
    } else if (e.key === "ArrowLeft" && index > 0) {
      otpRefs.current[index - 1]?.focus();
    } else if (e.key === "ArrowRight" && index < 5) {
      otpRefs.current[index + 1]?.focus();
    }
  };

  const handleVerifyOtp = async (e: React.FormEvent) => {
    e.preventDefault();
    if (loading) return;
    if (otpValue.length !== 6) {
      setErrorMsg("Please enter all 6 digits of your verification code.");
      return;
    }

    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await apiPost<{
        verified: boolean;
        message: string;
        reset_token: string;
      }>("/api/auth/verify-otp", { email, otp: otpValue });

      setResetToken(res.reset_token);
      setInfoMsg(res.message);
      setStage("reset");
    } catch (err: any) {
      setErrorMsg(err?.message || "Verification failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleResetPassword = async (e: React.FormEvent) => {
    e.preventDefault();
    if (loading) return;
    if (strength.score < 5) {
      setErrorMsg("Please satisfy all password strength requirements before resetting.");
      return;
    }
    if (newPassword !== confirmPassword) {
      setErrorMsg("New password and confirmation password do not match.");
      return;
    }

    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await apiPost<{ reset: boolean; message: string }>(
        "/api/auth/reset-password",
        {
          email,
          reset_token: resetToken,
          new_password: newPassword,
          confirm_password: confirmPassword,
        }
      );
      setInfoMsg(res.message);
      setStage("success");
    } catch (err: any) {
      setErrorMsg(err?.message || "Password reset failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleCopyDemoOtp = () => {
    if (!demoOtp) return;
    navigator.clipboard.writeText(demoOtp);
    setCopiedOtp(true);
    setTimeout(() => setCopiedOtp(false), 1800);
  };

  const stageStep = stage === "identify" ? 1 : stage === "otp" ? 2 : 3;

  return (
    <div className="min-h-screen bv-mesh-bg bv-grid-overlay relative flex flex-col justify-between overflow-hidden bg-[#0B1220] text-[#F5F7FA]">
      <div className="pointer-events-none absolute -top-24 -right-24 h-80 w-80 rounded-full bg-[#35C6F4]/15 blur-3xl" />
      <div className="pointer-events-none absolute -bottom-24 -left-24 h-80 w-80 rounded-full bg-[#8B5CF6]/18 blur-3xl" />

      <header className="relative z-10 mx-auto flex w-full max-w-6xl items-center justify-between px-4 sm:px-6 py-5">
        <Link
          to="/login"
          className="inline-flex items-center gap-2 rounded-xl border border-[var(--border-glass)] bg-[var(--bg-glass)] px-3.5 py-2 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] backdrop-blur-md transition"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Back to Sign In
        </Link>

        <button
          type="button"
          onClick={toggleTheme}
          className="rounded-xl border border-[var(--border-glass)] bg-[var(--bg-glass)] p-2.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)] backdrop-blur-md transition cursor-pointer"
          aria-label="Toggle theme"
        >
          {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>
      </header>

      <main className="relative z-10 mx-auto flex w-full max-w-md flex-1 items-center justify-center px-4 py-6">
        <motion.div
          key={stage}
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.28 }}
          className="w-full rounded-3xl border border-[#35C6F4]/25 bg-[#14233B]/80 p-6 sm:p-8 shadow-2xl shadow-black/50 backdrop-blur-xl glass-card-glow"
        >
          <div className="flex flex-col items-center text-center mb-5">
            <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-[#8B5CF6] via-[#00B8A9] to-[#35C6F4] text-white shadow-lg">
              {stage === "success" ? (
                <CheckCircle2 className="h-6 w-6" />
              ) : (
                <KeyRound className="h-6 w-6" />
              )}
            </div>
            <div className="text-xs font-extrabold tracking-[0.18em] text-[#35C6F4] uppercase">
              Beyond Vision Recovery
            </div>
            <h1 className="mt-1 text-xl sm:text-2xl font-bold text-[var(--text-primary)]">
              {stage === "identify" && "Reset Your Password"}
              {stage === "otp" && "Enter 6-Digit Verification Code"}
              {stage === "reset" && "Create New Password"}
              {stage === "success" && "Password Updated"}
            </h1>
          </div>

          {/* 3-Stage Progress Stepper */}
          {stage !== "success" && (
            <div className="mb-5 flex items-center justify-between gap-2 text-[11px]">
              {[
                { step: 1, label: "1. Identify" },
                { step: 2, label: "2. Verify OTP" },
                { step: 3, label: "3. New Password" },
              ].map((s) => (
                <div
                  key={s.step}
                  className={`flex-1 rounded-lg border px-2 py-1.5 text-center font-semibold transition ${
                    stageStep === s.step
                      ? "border-[#35C6F4]/60 bg-[#35C6F4]/15 text-[#35C6F4]"
                      : stageStep > s.step
                      ? "border-[#00B8A9]/50 bg-[#00B8A9]/15 text-[#00B8A9]"
                      : "border-[var(--border-glass)] bg-white/5 text-[var(--text-muted)]"
                  }`}
                >
                  {s.label}
                </div>
              ))}
            </div>
          )}

          {infoMsg && (
            <div className="mb-4 rounded-xl border border-[#00B8A9]/40 bg-[#00B8A9]/12 px-3.5 py-2.5 text-xs text-[var(--text-primary)]">
              {infoMsg}
            </div>
          )}

          {errorMsg && (
            <div
              id="fp-error"
              role="alert"
              className="mb-4 flex items-start gap-2 rounded-xl border border-rose-500/40 bg-rose-500/12 px-3.5 py-2.5 text-xs text-rose-300"
            >
              <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
              <span>{errorMsg}</span>
            </div>
          )}

          {/* STAGE 1: IDENTIFY ACCOUNT */}
          {stage === "identify" && (
            <form onSubmit={handleRequestOtp} className="space-y-4" noValidate>
              <p className="text-xs text-[var(--text-secondary)]">
                Enter your registered campus email address to receive a verification code.
              </p>
              <div>
                <label
                  htmlFor="fp-email"
                  className="mb-1.5 block text-xs font-semibold text-[var(--text-secondary)]"
                >
                  Registered Email Address
                </label>
                <div className="relative">
                  <Mail className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[#35C6F4]" />
                  <input
                    id="fp-email"
                    type="email"
                    autoComplete="email"
                    aria-invalid={Boolean(errorMsg)}
                    aria-describedby={errorMsg ? "fp-error" : undefined}
                    value={email}
                    onChange={(e) => {
                      setEmail(e.target.value);
                      if (errorMsg) setErrorMsg(null);
                    }}
                    placeholder="demo@beyondvision.ai"
                    className="w-full rounded-xl border border-[var(--border-glass)] bg-white/5 pl-10 pr-4 py-2.5 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[#35C6F4]/70 focus:outline-none"
                  />
                </div>
              </div>

              <button
                type="submit"
                disabled={loading}
                className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#8B5CF6] via-[#00B8A9] to-[#35C6F4] px-5 py-3 text-sm font-semibold text-white shadow-lg disabled:opacity-60 cursor-pointer"
              >
                {loading ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Generating Code...
                  </>
                ) : (
                  <>
                    <Sparkles className="h-4 w-4" />
                    Continue
                  </>
                )}
              </button>
            </form>
          )}

          {/* STAGE 2: 6-DIGIT OTP VERIFICATION */}
          {stage === "otp" && (
            <form onSubmit={handleVerifyOtp} className="space-y-4">
              {demoMode && (
                <div className="rounded-2xl border border-amber-400/40 bg-amber-500/10 p-3.5 text-xs space-y-2">
                  <div className="font-semibold text-amber-300">
                    {demoNotice ||
                      "Demo mode: No actual email was sent. Your development verification code is displayed for testing."}
                  </div>
                  {demoOtp && (
                    <div className="flex items-center justify-between gap-2 rounded-xl border border-amber-400/30 bg-black/25 px-3 py-2">
                      <div>
                        <span className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                          Development OTP
                        </span>
                        <div className="font-mono text-lg font-bold tracking-[0.28em] text-[#35C6F4]">
                          {demoOtp}
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={handleCopyDemoOtp}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-[#35C6F4]/40 bg-[#35C6F4]/15 px-3 py-1.5 text-xs font-semibold text-[#35C6F4] hover:bg-[#35C6F4]/25 cursor-pointer"
                      >
                        {copiedOtp ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                        {copiedOtp ? "Copied" : "Copy"}
                      </button>
                    </div>
                  )}
                </div>
              )}

              <div>
                <label className="mb-2 block text-xs font-semibold text-[var(--text-secondary)] text-center">
                  6-Digit Verification Code (expires in 5 minutes)
                </label>
                <div className="grid grid-cols-6 gap-2">
                  {otpDigits.map((digit, idx) => (
                    <input
                      key={idx}
                      ref={(el) => {
                        otpRefs.current[idx] = el;
                      }}
                      type="text"
                      inputMode="numeric"
                      autoComplete={idx === 0 ? "one-time-code" : "off"}
                      maxLength={6}
                      value={digit}
                      onChange={(e) => handleOtpChange(idx, e.target.value)}
                      onKeyDown={(e) => handleOtpKeyDown(idx, e)}
                      aria-label={`OTP digit ${idx + 1}`}
                      className="h-12 w-full rounded-xl border border-[var(--border-glass)] bg-white/5 text-center font-mono text-lg font-bold text-[var(--text-primary)] focus:border-[#35C6F4] focus:outline-none"
                    />
                  ))}
                </div>
              </div>

              <button
                type="submit"
                disabled={loading || otpValue.length !== 6}
                className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#8B5CF6] via-[#00B8A9] to-[#35C6F4] px-5 py-3 text-sm font-semibold text-white shadow-lg disabled:opacity-50 cursor-pointer"
              >
                {loading ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Verifying Code...
                  </>
                ) : (
                  <>
                    <ShieldCheck className="h-4 w-4" />
                    Verify OTP
                  </>
                )}
              </button>

              <div className="flex items-center justify-between pt-1 text-xs">
                <button
                  type="button"
                  onClick={() => {
                    setStage("identify");
                    setErrorMsg(null);
                  }}
                  className="text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
                >
                  Change email
                </button>
                <button
                  type="button"
                  disabled={cooldown > 0 || loading}
                  onClick={() => handleRequestOtp()}
                  className="inline-flex items-center gap-1.5 font-semibold text-[#35C6F4] disabled:text-[var(--text-muted)] cursor-pointer"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  {cooldown > 0 ? `Resend OTP (${cooldown}s)` : "Resend OTP"}
                </button>
              </div>
            </form>
          )}

          {/* STAGE 3: RESET PASSWORD */}
          {stage === "reset" && (
            <form onSubmit={handleResetPassword} className="space-y-4" noValidate>
              <div>
                <label
                  htmlFor="new-pw"
                  className="mb-1.5 block text-xs font-semibold text-[var(--text-secondary)]"
                >
                  New Password
                </label>
                <div className="relative">
                  <Lock className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[#35C6F4]" />
                  <input
                    id="new-pw"
                    type={showNewPw ? "text" : "password"}
                    autoComplete="new-password"
                    aria-invalid={Boolean(errorMsg)}
                    aria-describedby={errorMsg ? "fp-error" : undefined}
                    value={newPassword}
                    onChange={(e) => {
                      setNewPassword(e.target.value);
                      if (errorMsg) setErrorMsg(null);
                    }}
                    placeholder="Minimum 8 characters"
                    className="w-full rounded-xl border border-[var(--border-glass)] bg-white/5 pl-10 pr-11 py-2.5 text-sm text-[var(--text-primary)] focus:border-[#35C6F4]/70 focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => setShowNewPw((v) => !v)}
                    className="absolute right-3 top-1/2 -translate-y-1/2 p-1 text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
                    aria-label={showNewPw ? "Hide new password" : "Show new password"}
                  >
                    {showNewPw ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                  </button>
                </div>

                {/* Live Password Strength Indicator */}
                <div className="mt-2 space-y-1.5">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="text-[var(--text-muted)]">Strength:</span>
                    <span
                      className={`font-semibold ${
                        strength.score <= 2
                          ? "text-rose-300"
                          : strength.score <= 4
                          ? "text-amber-300"
                          : "text-emerald-300"
                      }`}
                    >
                      {strength.label}
                    </span>
                  </div>
                  <div className="grid grid-cols-5 gap-1">
                    {[1, 2, 3, 4, 5].map((lvl) => (
                      <div
                        key={lvl}
                        className={`h-1.5 rounded-full transition ${
                          strength.score >= lvl
                            ? strength.score <= 2
                              ? "bg-rose-500"
                              : strength.score <= 4
                              ? "bg-amber-400"
                              : "bg-[#00B8A9]"
                            : "bg-white/10"
                        }`}
                      />
                    ))}
                  </div>
                  <div className="grid grid-cols-2 gap-1 pt-1 text-[10px]">
                    {strength.checks.map((chk) => (
                      <span
                        key={chk.label}
                        className={chk.ok ? "text-emerald-300" : "text-[var(--text-muted)]"}
                      >
                        {chk.ok ? "✓" : "•"} {chk.label}
                      </span>
                    ))}
                  </div>
                </div>
              </div>

              <div>
                <label
                  htmlFor="confirm-pw"
                  className="mb-1.5 block text-xs font-semibold text-[var(--text-secondary)]"
                >
                  Confirm Password
                </label>
                <div className="relative">
                  <Lock className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[#8B5CF6]" />
                  <input
                    id="confirm-pw"
                    type={showConfirmPw ? "text" : "password"}
                    autoComplete="new-password"
                    aria-invalid={Boolean(errorMsg)}
                    aria-describedby={errorMsg ? "fp-error" : undefined}
                    value={confirmPassword}
                    onChange={(e) => {
                      setConfirmPassword(e.target.value);
                      if (errorMsg) setErrorMsg(null);
                    }}
                    placeholder="Re-enter your new password"
                    className="w-full rounded-xl border border-[var(--border-glass)] bg-white/5 pl-10 pr-11 py-2.5 text-sm text-[var(--text-primary)] focus:border-[#8B5CF6]/70 focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => setShowConfirmPw((v) => !v)}
                    className="absolute right-3 top-1/2 -translate-y-1/2 p-1 text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
                    aria-label={showConfirmPw ? "Hide confirm password" : "Show confirm password"}
                  >
                    {showConfirmPw ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                  </button>
                </div>
              </div>

              <button
                type="submit"
                disabled={loading}
                className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#8B5CF6] via-[#00B8A9] to-[#35C6F4] px-5 py-3 text-sm font-semibold text-white shadow-lg disabled:opacity-60 cursor-pointer"
              >
                {loading ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Updating Password...
                  </>
                ) : (
                  "Reset Password"
                )}
              </button>
            </form>
          )}

          {/* STAGE 4: SUCCESS CONFIRMATION */}
          {stage === "success" && (
            <div className="space-y-4 text-center">
              <p className="text-xs sm:text-sm text-[var(--text-secondary)]">
                Your password has been securely updated with bcrypt. Sign in with your new credentials to continue.
              </p>
              <Link
                to="/login"
                className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#8B5CF6] via-[#00B8A9] to-[#35C6F4] px-5 py-3 text-sm font-semibold text-white shadow-lg hover:brightness-110 transition"
              >
                Back to Sign In
              </Link>
            </div>
          )}
        </motion.div>
      </main>

      <footer className="relative z-10 py-4 text-center text-[11px] text-[var(--text-muted)]">
        Beyond Vision — Secure Account Recovery
      </footer>
    </div>
  );
}
