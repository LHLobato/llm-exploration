export interface UserProfile {
  id: string;
  username: string;
  first_name: string;
  last_name: string;
  full_name: string;
  birth_date: string;
  email: string;
  is_adult: boolean;
}

export interface ApiKeyMetadata {
  id: string;
  name: string;
  key_prefix: string;
  status: 'active' | 'revoked' | 'expired';
  created_at: string;
  last_used_at: string | null;
  expires_at: string | null;
  revoked_at: string | null;
}

export interface MeResponse extends UserProfile {
  has_active_key: boolean;
  can_generate_key: boolean;
  key_status: 'active' | 'none' | 'revoked' | 'age_restricted';
  key_id: string | null;
  key_prefix: string | null;
  last_used_at: string | null;
  api_key: ApiKeyMetadata | null;
}

export interface SessionResponse {
  access_token: string;
  refresh_token: string;
  user: UserProfile;
}

export interface CreatedKeyResponse {
  id: string;
  name: string;
  key: string;
  key_prefix: string;
  status: 'active';
  created_at: string;
  shown_once: boolean;
}

export interface DomainAnalysisResponse {
  id: string;
  domain: string;
  registered_domain: string;
  verdict: 'malicious' | 'benign';
  label_id: 0 | 1;
  score: number;
  threshold: number;
  model_version: string;
  model_scores: {
    vision_cnn: number;
    tabular_mlp: number;
    text_llm: number;
  };
  meta_weights: {
    vision_cnn: number;
    tabular_mlp: number;
    text_llm: number;
    intercept: number;
  };
  partial: boolean;
  cached: boolean;
  latency_ms: number;
  analyzed_at: string;
  artifacts: {
    structured_prompt: string;
    gadf_image_base64: string;
  };
  features: {
    lexical: Record<string, number>;
    dns_counts_and_flags: Record<string, number>;
    ttl_stats: Record<string, number>;
    soa_params: Record<string, number>;
    whois_and_risk: Record<string, number>;
  };
  evidence: {
    dns?: {
      a_records?: string[];
      aaaa_records?: string[];
      mx_records?: string[];
      ns_records?: string[];
      cname_records?: string[];
      soa?: Record<string, unknown> | null;
    };
    whois?: {
      present?: boolean;
      creation_date?: string | null;
      updated_date?: string | null;
      expiration_date?: string | null;
      registrar?: string | null;
    };
    geo_asn?: {
      countries?: string[];
      asns?: string[];
      ccr?: number;
      cca?: number;
    };
    notes?: string[];
  };
}

export interface UsageHistoryItem {
  id: string;
  analysis_id: string | null;
  domain: string;
  verdict: 'malicious' | 'benign' | null;
  score: number | null;
  channel: 'web' | 'api';
  cached: boolean;
  status_code: number;
  latency_ms: number;
  created_at: string;
}

export interface UsageResponse {
  active_key_prefix: string | null;
  quota: {
    limit_per_minute: number;
    used_last_minute: number;
    remaining_minute: number;
    limit_per_day: number;
    used_today: number;
    remaining_day: number;
  };
  metrics: {
    total_recent_requests: number;
    malicious_count: number;
    benign_count: number;
    avg_latency_ms: number;
  };
  history: UsageHistoryItem[];
}
