# =============================================================================
# Domain Detection API — Production Dockerfile (Compatível com Hugging Face Spaces e Servidor Docker)
# Suporta deploy em Hugging Face Spaces (UID 1000, porta 7860, download ONNX via HF_MODEL_REPO_ID)
# ou servidor CPU/GPU próprio:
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
    HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}" \
    PORT=7860 \
    WORKERS=1

# Dependências de sistema necessárias para WHOIS, healthcheck e libgomp1 (XGBoost / ONNX Runtime)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    whois \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Usuário UID 1000 exigido pelo Hugging Face Spaces
RUN useradd -m -u 1000 user

WORKDIR /app

# 1. Instala PyTorch (CPU por padrão para imagem enxuta, ou CUDA via TORCH_INDEX_URL)
RUN pip install --upgrade pip \
    && pip install torch torchvision --index-url "${TORCH_INDEX_URL}"

# 2. Instala dependências da API aproveitando cache de camadas do Docker
COPY requirements.txt .
RUN pip install -r requirements.txt

# 3. Copia código da aplicação, tabelas de enriquecimento e estrutura de modelos
COPY --chown=user:user app ./app
COPY --chown=user:user tables ./tables
COPY --chown=user:user sql ./sql
COPY --chown=user:user pyproject.toml ./pyproject.toml
RUN mkdir -p /app/models /home/user/.cache/huggingface \
    && chown -R user:user /app /home/user

USER user

EXPOSE 7860 8000

HEALTHCHECK --interval=20s --timeout=5s --start-period=45s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-7860}/healthz" || exit 1

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers ${WORKERS:-1} --proxy-headers --forwarded-allow-ips='*'"]
