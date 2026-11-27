"""Configurações centralizadas da API carregadas via variáveis de ambiente."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BASE_DIR.parent


def _load_dotenv_file(dotenv_path: Path) -> None:
    """Carrega variáveis de `api/.env` caso não estejam definidas no ambiente do processo (última linha prevalece)."""
    if not dotenv_path.is_file():
        return
    try:
        parsed_vars: dict[str, str] = {}
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            k = key.strip()
            v = val.strip().strip('"').strip("'")
            if k:
                parsed_vars[k] = v
        for k, v in parsed_vars.items():
            if k not in os.environ:
                os.environ[k] = v
    except Exception:
        pass


def _resolve_database_url() -> str:
    """
    Resolve `DATABASE_URL` aceitando também casos em que a URI `postgresql://...`
    foi colocada em `SUPABASE_URL` e removendo colchetes `[senha]` do template do Supabase.
    """
    import re

    raw_db = os.getenv("DATABASE_URL")
    raw_supa = os.getenv("SUPABASE_URL", "")
    if not raw_db and raw_supa.startswith(("postgresql://", "postgres://")):
        raw_db = raw_supa
    dsn = raw_db or "postgresql://postgres:postgres@localhost:54322/postgres"
    # Remove colchetes acidentais na senha: postgresql://user:[password]@host -> postgresql://user:password@host
    return re.sub(r":\[([^\]]+)\]@", r":\1@", dsn)


_load_dotenv_file(BASE_DIR / ".env")


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_list(name: str, default: list[str]) -> list[str]:
    val = os.getenv(name)
    if not val:
        return list(default)
    cleaned = val.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        try:
            import json

            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                return [str(item).strip().rstrip("/") for item in parsed if str(item).strip()]
        except Exception:
            pass
    return [item.strip().rstrip("/") for item in cleaned.split(",") if item.strip()]


def _resolve_cors_origins() -> list[str]:
    """
    Resolve a lista estrita de domínios permitidos no CORS:
    1. Se `FRONTEND_ORIGIN` (ou `FRONTEND_URL`) for definido, restringe ao(s) domínio(s) do front
       (e inclui `CORS_ORIGINS` extras, se informados).
    2. Se apenas `CORS_ORIGINS` for definido, utiliza a lista configurada.
    3. Caso nenhum esteja definido, permite apenas a origem local do frontend (`http://localhost:3000`).
    Nunca utiliza wildcard `*` quando `allow_credentials=True`.
    """
    frontend_raw = (os.getenv("FRONTEND_ORIGIN") or os.getenv("FRONTEND_URL") or "").strip()
    cors_raw = (os.getenv("CORS_ORIGINS") or "").strip()

    origins: list[str] = []
    if frontend_raw:
        for item in _env_list("FRONTEND_ORIGIN", [frontend_raw]):
            if item and item != "*" and item not in origins:
                origins.append(item)
    if cors_raw:
        for item in _env_list("CORS_ORIGINS", []):
            if item and item != "*" and item not in origins:
                origins.append(item)

    if origins:
        return origins

    return ["http://localhost:3000"]


@dataclass(frozen=True)
class Settings:
    """Configurações tipadas do serviço da API (doc 01)."""

    app_name: str = field(default_factory=lambda: os.getenv("APP_NAME", "Domain Detection API"))
    app_version: str = field(default_factory=lambda: os.getenv("APP_VERSION", "0.1.0"))
    environment: str = field(default_factory=lambda: os.getenv("ENVIRONMENT", "development"))
    debug: bool = field(default_factory=lambda: _env_bool("DEBUG", False))
    api_v1_prefix: str = field(default_factory=lambda: os.getenv("API_V1_PREFIX", "/v1"))
    enable_docs: bool = field(
        default_factory=lambda: _env_bool(
            "ENABLE_DOCS", os.getenv("ENVIRONMENT", "development").lower() != "production"
        )
    )

    # CORS — Restrito apenas ao domínio do Frontend configurado em FRONTEND_ORIGIN / CORS_ORIGINS
    frontend_origin: str = field(
        default_factory=lambda: (
            os.getenv("FRONTEND_ORIGIN")
            or os.getenv("FRONTEND_URL")
            or "http://localhost:3000"
        )
        .strip()
        .rstrip("/")
    )
    cors_origins: list[str] = field(default_factory=_resolve_cors_origins)
    cors_origin_regex: str | None = field(
        default_factory=lambda: (os.getenv("CORS_ORIGIN_REGEX") or "").strip() or None
    )

    # Supabase & PostgreSQL
    supabase_url: str = field(
        default_factory=lambda: os.getenv("SUPABASE_URL", "http://localhost:54321")
    )
    supabase_anon_key: str = field(
        default_factory=lambda: os.getenv("SUPABASE_ANON_KEY", "dev-anon-key")
    )
    supabase_service_role_key: str = field(
        default_factory=lambda: os.getenv("SUPABASE_SERVICE_ROLE_KEY", "dev-service-role-key")
    )
    supabase_jwt_secret: str = field(
        default_factory=lambda: os.getenv(
            "SUPABASE_JWT_SECRET", "dev-super-secret-jwt-token-with-at-least-32-characters"
        )
    )
    database_url: str = field(default_factory=_resolve_database_url)
    use_postgres_db: bool = field(
        default_factory=lambda: _env_bool("USE_POSTGRES_DB", False)
    )
    # SMTP / Envio de E-mail de OTP
    smtp_host: str | None = field(
        default_factory=lambda: os.getenv("SMTP_HOST", "smtp.gmail.com")
    )
    smtp_port: int = field(default_factory=lambda: int(os.getenv("SMTP_PORT", "587")))
    smtp_user: str | None = field(
        default_factory=lambda: os.getenv("SMTP_USER")
    )
    smtp_password: str | None = field(
        default_factory=lambda: os.getenv("SMTP_PASSWORD") or os.getenv("SMTP_PASS")
    )
    smtp_from_email: str = field(
        default_factory=lambda: os.getenv("SMTP_FROM_EMAIL")
        or os.getenv("SMTP_USER")
        or "noreply@domaindetection.local"
    )

    # Segurança de Chaves de API (HMAC-SHA256 + Pepper)
    api_key_pepper: str = field(
        default_factory=lambda: os.getenv(
            "API_KEY_PEPPER", "dev-secret-pepper-change-in-production-32b"
        )
    )
    api_key_prefix_tag: str = field(default_factory=lambda: os.getenv("API_KEY_PREFIX_TAG", "dmd"))
    min_adult_age_years: int = field(
        default_factory=lambda: int(os.getenv("MIN_ADULT_AGE_YEARS", "18"))
    )

    # Rate Limiting & Quotas (doc 08)
    rate_limit_per_minute: int = field(
        default_factory=lambda: int(os.getenv("RATE_LIMIT_PER_MINUTE", "10000"))
    )
    rate_limit_per_day: int = field(
        default_factory=lambda: int(os.getenv("RATE_LIMIT_PER_DAY", "100000"))
    )
    ip_rate_limit_per_minute: int = field(
        default_factory=lambda: int(os.getenv("IP_RATE_LIMIT_PER_MINUTE", "20"))
    )

    # Coleta de Rede (DNS / WHOIS)
    dns_timeout_s: float = field(default_factory=lambda: float(os.getenv("DNS_TIMEOUT_S", "1.0")))
    whois_timeout_s: float = field(
        default_factory=lambda: float(os.getenv("WHOIS_TIMEOUT_S", "3.0"))
    )

    # Caminho dos Modelos e Artefatos do Ensemble em api/models/ (ou baixados do Hugging Face Hub privado)
    models_root: Path = field(
        default_factory=lambda: Path(os.getenv("MODELS_ROOT", str(BASE_DIR / "models")))
    )
    cnn_checkpoint: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "CNN_CHECKPOINT",
                str(
                    (BASE_DIR / "models" / "onnx" / "fastvit" / "fastvit_gadf_42.onnx")
                    if (BASE_DIR / "models" / "onnx" / "fastvit" / "fastvit_gadf_42.onnx").is_file()
                    else (BASE_DIR / "models" / "FastViT-GADF-42-Domain-Custom_20.pth")
                ),
            )
        )
    )
    mlp_checkpoint: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "MLP_CHECKPOINT",
                str(BASE_DIR / "models" / "xgboost_seed42.joblib"),
            )
        )
    )
    llm_checkpoint: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "LLM_CHECKPOINT",
                str(
                    (BASE_DIR / "models" / "onnx" / "bert")
                    if (BASE_DIR / "models" / "onnx" / "bert" / "model.onnx").is_file()
                    else (
                        BASE_DIR
                        / "models"
                        / "BERT-Base"
                        / "domain-enriched-tokenized-None"
                        / "best"
                    )
                ),
            )
        )
    )
    llm_base_model: str = field(
        default_factory=lambda: os.getenv("LLM_BASE_MODEL", "google-bert/bert-base-uncased")
    )
    hf_model_repo_id: str | None = field(
        default_factory=lambda: (os.getenv("HF_MODEL_REPO_ID") or os.getenv("HF_REPO_ID") or "").strip()
        or None
    )
    hf_token: str | None = field(
        default_factory=lambda: os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    )
    tabular_scaler_path: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "TABULAR_SCALER_PATH",
                str(BASE_DIR / "models" / "tabular_scaler.joblib"),
            )
        )
    )
    meta_model_path: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "META_MODEL_PATH",
                str(BASE_DIR / "models" / "meta_model_bert_xgboost.joblib"),
            )
        )
    )
    ccr_cca_lookup_path: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "CCR_CCA_LOOKUP_PATH",
                str(BASE_DIR / "models" / "ccr_cca_lookup.json"),
            )
        )
    )
    tables_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("TABLES_DIR", str(BASE_DIR / "tables"))
        )
    )
    inference_device: str = field(default_factory=lambda: os.getenv("INFERENCE_DEVICE", "cuda"))
    decision_threshold: float = field(
        default_factory=lambda: float(os.getenv("DECISION_THRESHOLD", "0.5"))
    )
    model_version: str = field(
        default_factory=lambda: os.getenv(
            "MODEL_VERSION", "ensemble-v1-fastvit-xgboost-bert"
        )
    )
    eager_load_models: bool = field(
        default_factory=lambda: _env_bool("EAGER_LOAD_MODELS", False)
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Retorna instância singleton das configurações."""
    return Settings()
