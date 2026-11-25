#!/usr/bin/env bash
# =============================================================================
# run_web.sh — Instala dependências (se necessário) e inicia o Frontend React
#
# Uso:
#   ./run_web.sh
# =============================================================================

set -euo pipefail

# Garante o Node v20 do NVM no PATH caso ainda não esteja carregado
if [ -d "$HOME/.nvm/versions/node" ]; then
  LATEST_NODE_BIN="$(ls -d "$HOME"/.nvm/versions/node/v*/bin 2>/dev/null | sort -V | tail -n 1 || true)"
  if [ -n "${LATEST_NODE_BIN}" ]; then
    export PATH="${LATEST_NODE_BIN}:$PATH"
  fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "${SCRIPT_DIR}/package.json" ]; then
  WEB_DIR="${SCRIPT_DIR}"
elif [ -d "${SCRIPT_DIR}/../web" ]; then
  WEB_DIR="$(cd "${SCRIPT_DIR}/../web" && pwd)"
else
  echo "[ERRO] Diretório 'web' não encontrado." >&2
  exit 1
fi

cd "${WEB_DIR}"

export VITE_API_PROXY_TARGET="${VITE_API_PROXY_TARGET:-http://localhost:8000}"
PORT="${PORT:-3000}"

if [ ! -d "node_modules" ]; then
  echo "[1/2] Instalando dependências do React/Vite em ${WEB_DIR}..."
  npm install
fi

echo "[2/2] Iniciando Frontend React em http://localhost:${PORT} (conectado à API em ${VITE_API_PROXY_TARGET})..."
exec npm run dev -- --host 0.0.0.0 --port "${PORT}"
