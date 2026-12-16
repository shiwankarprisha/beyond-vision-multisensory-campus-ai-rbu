import React, { Suspense, lazy, useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { Layout } from "./components/Layout";
import { LoadingPanel } from "./components/UI";
import { AuthProvider, useAuth } from "./context/AuthContext";
import { LandingPage } from "./pages/LandingPage";

const OverviewPage = lazy(() =>
  import("./pages/OverviewPage").then((m) => ({ default: m.OverviewPage }))
);
const AudioPage = lazy(() =>
  import("./pages/AudioPage").then((m) => ({ default: m.AudioPage }))
);
const VideoPage = lazy(() =>
  import("./pages/VideoPage").then((m) => ({ default: m.VideoPage }))
);
const TextPage = lazy(() =>
  import("./pages/TextPage").then((m) => ({ default: m.TextPage }))
);
const SensorPage = lazy(() =>
  import("./pages/SensorPage").then((m) => ({ default: m.SensorPage }))
);
const AssistantPage = lazy(() =>
  import("./pages/AssistantPage").then((m) => ({ default: m.AssistantPage }))
);
const AnalyticsPage = lazy(() =>
  import("./pages/AnalyticsPage").then((m) => ({ default: m.AnalyticsPage }))
);
const SettingsPage = lazy(() =>
  import("./pages/SettingsPage").then((m) => ({ default: m.SettingsPage }))
);
const NotFoundPage = lazy(() =>
  import("./pages/NotFoundPage").then((m) => ({ default: m.NotFoundPage }))
);
const LoginPage = lazy(() =>
  import("./pages/LoginPage").then((m) => ({ default: m.LoginPage }))
);
const ForgotPasswordPage = lazy(() =>
  import("./pages/ForgotPasswordPage").then((m) => ({ default: m.ForgotPasswordPage }))
);

const ROUTE_TITLES: Record<string, string> = {
  "/": "Beyond Vision — Multi-Sensory Campus AI",
  "/login": "Sign In | Beyond Vision",
  "/forgot-password": "Forgot Password | Beyond Vision",
  "/dashboard": "Overview | Beyond Vision",
  "/dashboard/audio": "Audio Intelligence | Beyond Vision",
  "/dashboard/video": "Video Intelligence | Beyond Vision",
  "/dashboard/text": "Text Intelligence | Beyond Vision",
  "/dashboard/sensor": "Sensor Intelligence | Beyond Vision",
  "/dashboard/assistant": "Cross-Modal AI Assistant | Beyond Vision",
  "/dashboard/analytics": "Analytics & Reports | Beyond Vision",
  "/dashboard/settings": "Settings | Beyond Vision",
};

function RouteTitleSync() {
  const { pathname } = useLocation();
  useEffect(() => {
    document.title = ROUTE_TITLES[pathname] || "Page Not Found | Beyond Vision";
  }, [pathname]);
  return null;
}

function ProtectedRoute({ children }: { children: React.ReactElement }) {
  const { user, loading } = useAuth();
  const location = useLocation();

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center p-6">
        <LoadingPanel label="Verifying your Beyond Vision session..." />
      </div>
    );
  }

  if (!user) {
    return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  }

  return children;
}

export function App() {
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    return (localStorage.getItem("bv-theme") as "dark" | "light") || "dark";
  });

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "light") {
      root.classList.add("light");
      root.classList.remove("dark");
    } else {
      root.classList.add("dark");
      root.classList.remove("light");
    }
    localStorage.setItem("bv-theme", theme);
  }, [theme]);

  const toggleTheme = () => setTheme((t) => (t === "dark" ? "light" : "dark"));

  return (
    <AuthProvider>
      <BrowserRouter>
        <RouteTitleSync />
        <Suspense fallback={<LoadingPanel label="Loading Beyond Vision module..." />}>
          <Routes>
            <Route path="/" element={<LandingPage theme={theme} toggleTheme={toggleTheme} />} />
            <Route path="/login" element={<LoginPage theme={theme} toggleTheme={toggleTheme} />} />
            <Route
              path="/forgot-password"
              element={<ForgotPasswordPage theme={theme} toggleTheme={toggleTheme} />}
            />
            <Route
              path="/dashboard"
              element={
                <ProtectedRoute>
                  <Layout theme={theme} toggleTheme={toggleTheme} />
                </ProtectedRoute>
              }
            >
              <Route index element={<OverviewPage />} />
              <Route path="audio" element={<AudioPage />} />
              <Route path="video" element={<VideoPage />} />
              <Route path="text" element={<TextPage />} />
              <Route path="sensor" element={<SensorPage />} />
              <Route path="assistant" element={<AssistantPage />} />
              <Route path="analytics" element={<AnalyticsPage />} />
              <Route path="settings" element={<SettingsPage theme={theme} toggleTheme={toggleTheme} />} />
            </Route>
            <Route path="*" element={<NotFoundPage />} />
          </Routes>
        </Suspense>
      </BrowserRouter>
    </AuthProvider>
  );
}

export default App;
