#!/usr/bin/env bash
# =============================================================================
# run_api.sh — Inicializa a Domain Detection API em servidor (Docker ou Python)
#
# Modos de uso:
#   ./run_api.sh                # Inicia em modo produção local (uvicorn)
#   ./run_api.sh --dev          # Inicia com hot-reload para desenvolvimento
#   ./run_api.sh --docker       # Faz build e sobe o container via Docker Compose
#   ./run_api.sh --docker-down  # Encerra o container Docker da API
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  echo "[INFO] Arquivo .env não encontrado. Criando a partir de .env.example..."
  cp .env.example .env
fi

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

PORT="${PORT:-8000}"
WORKERS="${WORKERS:-1}"
MODE="${1:-prod}"

case "${MODE}" in
  --docker)
    echo "[DOCKER] Subindo Domain Detection API na porta ${PORT} (FRONTEND_ORIGIN=${FRONTEND_ORIGIN:-http://localhost:3000})..."
    exec docker compose up --build -d
    ;;
  --docker-down)
    echo "[DOCKER] Encerrando container da Domain Detection API..."
    exec docker compose down
    ;;
  --dev)
    echo "[DEV] Iniciando API com hot-reload em http://0.0.0.0:${PORT} (CORS permitido: ${FRONTEND_ORIGIN:-http://localhost:3000})..."
    exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT}" --reload
    ;;
  *)
    echo "[PROD] Iniciando API em http://0.0.0.0:${PORT} com ${WORKERS} worker(s) (CORS permitido: ${FRONTEND_ORIGIN:-http://localhost:3000})..."
    exec uvicorn app.main:app \
      --host 0.0.0.0 \
      --port "${PORT}" \
      --workers "${WORKERS}" \
      --proxy-headers \
      --forwarded-allow-ips="*"
    ;;
esac
