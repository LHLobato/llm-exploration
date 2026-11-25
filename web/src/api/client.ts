import type {
  ApiKeyMetadata,
  CreatedKeyResponse,
  DomainAnalysisResponse,
  MeResponse,
  SessionResponse,
  UsageResponse,
} from './types';

const API_BASE_URL = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '');
const TOKEN_STORAGE_KEY = 'dmd_jwt_access_token';
const REFRESH_STORAGE_KEY = 'dmd_jwt_refresh_token';

export class ApiClientError extends Error {
  status: number;
  code: string;
  requestId?: string;

  constructor(message: string, status: number, code = 'error', requestId?: string) {
    super(message);
    this.name = 'ApiClientError';
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

export function getStoredAccessToken(): string | null {
  return sessionStorage.getItem(TOKEN_STORAGE_KEY);
}

export function setStoredSessionTokens(accessToken: string, refreshToken?: string): void {
  sessionStorage.setItem(TOKEN_STORAGE_KEY, accessToken);
  if (refreshToken) {
    sessionStorage.setItem(REFRESH_STORAGE_KEY, refreshToken);
  }
}

export function clearStoredSessionTokens(): void {
  sessionStorage.removeItem(TOKEN_STORAGE_KEY);
  sessionStorage.removeItem(REFRESH_STORAGE_KEY);
}

interface RequestOptions {
  method?: 'GET' | 'POST' | 'DELETE';
  body?: unknown;
  authMode?: 'jwt' | 'api_key' | 'public';
  explicitApiKey?: string;
}

async function apiRequest<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const { method = 'GET', body, authMode = 'jwt', explicitApiKey } = opts;
  const headers: Record<string, string> = {
    Accept: 'application/json',
  };

  if (body !== undefined) {
    headers['Content-Type'] = 'application/json';
  }

  if (authMode === 'api_key' && explicitApiKey?.trim()) {
    headers['X-API-Key'] = explicitApiKey.trim();
  } else if (authMode === 'jwt') {
    const token = getStoredAccessToken();
    if (token) {
      headers['Authorization'] = `Bearer ${token}`;
    }
  }

  const res = await fetch(`${API_BASE_URL}${path}`, {
    method,
    headers,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });

  if (res.status === 204) {
    return undefined as T;
  }

  let data: Record<string, unknown> = {};
  try {
    data = (await res.json()) as Record<string, unknown>;
  } catch {
    data = {};
  }

  if (!res.ok) {
    const errObj = (data?.error as Record<string, unknown>) || {};
    const msg =
      (typeof errObj.message === 'string' && errObj.message) ||
      (typeof data?.detail === 'string' && data.detail) ||
      `Falha na requisição (HTTP ${res.status}).`;
    const code = typeof errObj.code === 'string' ? errObj.code : `http_${res.status}`;
    const reqId =
      typeof errObj.request_id === 'string'
        ? errObj.request_id
        : res.headers.get('X-Request-Id') || undefined;
    throw new ApiClientError(msg, res.status, code, reqId);
  }

  return data as T;
}

// 1. Autenticação (/v1/auth/*)
export const authApi = {
  signup(payload: {
    username: string;
    first_name: string;
    last_name: string;
    birth_date: string;
    email: string;
    password: string;
  }) {
    return apiRequest<{ otp_required: boolean; email: string; expires_in_seconds: number }>(
      '/v1/auth/signup',
      { method: 'POST', body: payload, authMode: 'public' }
    );
  },

  verifySignupOtp(email: string, token: string) {
    return apiRequest<SessionResponse>('/v1/auth/signup/verify', {
      method: 'POST',
      body: { email, token },
      authMode: 'public',
    });
  },

  loginStep1(email: string, password: string) {
    return apiRequest<{ otp_required: boolean; expires_in_seconds: number }>('/v1/auth/login', {
      method: 'POST',
      body: { email, password },
      authMode: 'public',
    });
  },

  verifyLoginOtp(email: string, token: string) {
    return apiRequest<SessionResponse>('/v1/auth/login/verify', {
      method: 'POST',
      body: { email, token },
      authMode: 'public',
    });
  },

  resendOtp(email: string, flow: 'signup' | 'login' | 'reset') {
    return apiRequest<{ sent: boolean; cooldown_seconds: number }>('/v1/auth/otp/resend', {
      method: 'POST',
      body: { email, flow },
      authMode: 'public',
    });
  },

  requestPasswordReset(email: string) {
    return apiRequest<{ otp_required: boolean; expires_in_seconds: number }>(
      '/v1/auth/password/reset',
      { method: 'POST', body: { email }, authMode: 'public' }
    );
  },

  verifyPasswordReset(email: string, token: string, newPassword: string) {
    return apiRequest<{ password_updated: boolean }>('/v1/auth/password/reset/verify', {
      method: 'POST',
      body: { email, token, new_password: newPassword },
      authMode: 'public',
    });
  },

  logout() {
    return apiRequest<void>('/v1/auth/logout', { method: 'POST', authMode: 'jwt' });
  },
};

// 2. Perfil, Chaves de API e Uso (/v1/me, /v1/keys/*, /v1/usage)
export const keysApi = {
  getMe() {
    return apiRequest<MeResponse>('/v1/me', { method: 'GET', authMode: 'jwt' });
  },

  listKeys() {
    return apiRequest<{ items: ApiKeyMetadata[] }>('/v1/keys', { method: 'GET', authMode: 'jwt' });
  },

  createKey(name = 'default') {
    return apiRequest<CreatedKeyResponse>('/v1/keys', {
      method: 'POST',
      body: { name },
      authMode: 'jwt',
    });
  },

  rotateKey(keyId: string, name = 'default') {
    return apiRequest<CreatedKeyResponse>(`/v1/keys/${encodeURIComponent(keyId)}/rotate`, {
      method: 'POST',
      body: { name },
      authMode: 'jwt',
    });
  },

  revokeKey(keyId: string) {
    return apiRequest<ApiKeyMetadata>(`/v1/keys/${encodeURIComponent(keyId)}`, {
      method: 'DELETE',
      authMode: 'jwt',
    });
  },

  getUsage(limit = 50, offset = 0) {
    return apiRequest<UsageResponse>(`/v1/usage?limit=${limit}&offset=${offset}`, {
      method: 'GET',
      authMode: 'jwt',
    });
  },
};

// 3. Análise de Domínios (/v1/domains/*)
export const domainsApi = {
  analyzeDomain(
    domain: string,
    options?: { bypassCache?: boolean; explicitApiKey?: string }
  ) {
    const useExplicitKey = Boolean(options?.explicitApiKey?.trim());
    return apiRequest<DomainAnalysisResponse>('/v1/domains/analyze', {
      method: 'POST',
      body: {
        domain,
        bypass_cache: Boolean(options?.bypassCache),
      },
      authMode: useExplicitKey ? 'api_key' : 'jwt',
      explicitApiKey: options?.explicitApiKey,
    });
  },

  getAnalysisById(analysisId: string, explicitApiKey?: string) {
    const useExplicitKey = Boolean(explicitApiKey?.trim());
    return apiRequest<DomainAnalysisResponse>(
      `/v1/domains/analyses/${encodeURIComponent(analysisId)}`,
      {
        method: 'GET',
        authMode: useExplicitKey ? 'api_key' : 'jwt',
        explicitApiKey,
      }
    );
  },
};
