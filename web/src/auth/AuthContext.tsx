import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';
import {
  authApi,
  clearStoredSessionTokens,
  getStoredAccessToken,
  keysApi,
  setStoredSessionTokens,
} from '../api/client';
import type { MeResponse, SessionResponse } from '../api/types';

type ThemeMode = 'dark' | 'light';

interface AuthContextValue {
  me: MeResponse | null;
  accessToken: string | null;
  loading: boolean;
  sessionApiKey: string;
  setSessionApiKey: (key: string) => void;
  theme: ThemeMode;
  toggleTheme: () => void;
  establishSession: (session: SessionResponse) => Promise<void>;
  refreshMe: () => Promise<MeResponse | null>;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);
const THEME_STORAGE_KEY = 'domain_scanner_theme';

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [me, setMe] = useState<MeResponse | null>(null);
  const [accessToken, setAccessToken] = useState<string | null>(() => getStoredAccessToken());
  const [loading, setLoading] = useState<boolean>(true);
  const [sessionApiKey, setSessionApiKey] = useState<string>('');
  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    return saved === 'light' ? 'light' : 'dark';
  });

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(THEME_STORAGE_KEY, theme);
  }, [theme]);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));
  }, []);

  const refreshMe = useCallback(async (): Promise<MeResponse | null> => {
    const token = getStoredAccessToken();
    if (!token) {
      setMe(null);
      setAccessToken(null);
      return null;
    }
    try {
      const profile = await keysApi.getMe();
      setMe(profile);
      setAccessToken(token);
      return profile;
    } catch {
      clearStoredSessionTokens();
      setMe(null);
      setAccessToken(null);
      return null;
    }
  }, []);

  useEffect(() => {
    if (window.location.hash.includes('access_token=')) {
      const params = new URLSearchParams(window.location.hash.replace(/^#/, ''));
      const hashToken = params.get('access_token');
      const refreshToken = params.get('refresh_token') || undefined;
      if (hashToken) {
        setStoredSessionTokens(hashToken, refreshToken);
        window.history.replaceState(null, '', window.location.pathname);
      }
    }
    refreshMe().finally(() => setLoading(false));
  }, [refreshMe]);

  const establishSession = useCallback(
    async (session: SessionResponse) => {
      setStoredSessionTokens(session.access_token, session.refresh_token);
      setAccessToken(session.access_token);
      await refreshMe();
    },
    [refreshMe]
  );

  const logout = useCallback(async () => {
    try {
      await authApi.logout();
    } catch {
      // ignora erro se o token já tiver expirado
    } finally {
      clearStoredSessionTokens();
      setMe(null);
      setAccessToken(null);
      setSessionApiKey('');
    }
  }, []);

  return (
    <AuthContext.Provider
      value={{
        me,
        accessToken,
        loading,
        sessionApiKey,
        setSessionApiKey,
        theme,
        toggleTheme,
        establishSession,
        refreshMe,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth deve ser utilizado dentro de AuthProvider');
  }
  return ctx;
}
