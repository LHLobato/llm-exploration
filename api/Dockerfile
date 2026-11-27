# =============================================================================
# Domain Detection API — Production Dockerfile
# Suporta deploy em servidor CPU (padrão) ou GPU CUDA 12.4 via build-arg:
#   - CPU (padrão): docker build -t domain-detection-api ./api
#   - GPU (CUDA):   docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 -t domain-detection-api ./api
# =============================================================================
FROM python:3.11-slim-bookworm

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000 \
    WORKERS=1

# Dependências de sistema necessárias para WHOIS, healthcheck e libgomp1 (XGBoost / PyTorch)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    whois \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Usuário não-root para execução segura em produção
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home --shell /bin/bash appuser

WORKDIR /app

# 1. Instala PyTorch (CPU por padrão para imagem enxuta, ou CUDA via TORCH_INDEX_URL)
RUN pip install --upgrade pip \
    && pip install torch torchvision --index-url "${TORCH_INDEX_URL}"

# 2. Instala dependências da API aproveitando cache de camadas do Docker
COPY requirements.txt .
RUN pip install -r requirements.txt

# 3. Copia código da aplicação, tabelas de enriquecimento e modelos de inferência
COPY --chown=appuser:appuser app ./app
COPY --chown=appuser:appuser tables ./tables
COPY --chown=appuser:appuser models ./models
COPY --chown=appuser:appuser sql ./sql
COPY --chown=appuser:appuser pyproject.toml ./pyproject.toml

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=5s --start-period=45s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/healthz" || exit 1

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WORKERS:-1} --proxy-headers --forwarded-allow-ips='*'"]
