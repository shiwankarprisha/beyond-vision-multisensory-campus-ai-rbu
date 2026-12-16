import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { apiGet, apiPost } from "../lib/api";

export interface AuthUser {
  id: string;
  email: string;
  username: string;
  display_name: string;
  role: string;
  is_demo: boolean;
}

interface AuthContextValue {
  user: AuthUser | null;
  loading: boolean;
  login: (identifier: string, password: string, rememberMe: boolean) => Promise<AuthUser>;
  logout: () => Promise<void>;
  refreshAuth: () => Promise<AuthUser | null>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [loading, setLoading] = useState(true);

  const refreshAuth = useCallback(async (): Promise<AuthUser | null> => {
    try {
      const res = await apiGet<{ authenticated: boolean; user: AuthUser }>("/api/auth/me");
      setUser(res.user);
      return res.user;
    } catch {
      setUser(null);
      return null;
    }
  }, []);

  useEffect(() => {
    refreshAuth().finally(() => setLoading(false));
  }, [refreshAuth]);

  const login = useCallback(
    async (identifier: string, password: string, rememberMe: boolean): Promise<AuthUser> => {
      const res = await apiPost<{ authenticated: boolean; user: AuthUser }>("/api/auth/login", {
        identifier,
        password,
        remember_me: rememberMe,
      });
      setUser(res.user);
      return res.user;
    },
    []
  );

  const logout = useCallback(async () => {
    await apiPost("/api/auth/logout", {}).catch(() => {});
    setUser(null);
  }, []);

  return (
    <AuthContext.Provider value={{ user, loading, login, logout, refreshAuth }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside AuthProvider");
  }
  return ctx;
}
