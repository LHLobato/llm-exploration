#!/usr/bin/env bash
# =============================================================================
# run_web.sh — Inicia o Frontend React (llm-exploration/web ou api/web)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -d "${SCRIPT_DIR}/../web" ] && [ -f "${SCRIPT_DIR}/../web/package.json" ]; then
  exec "${SCRIPT_DIR}/../web/run_web.sh" "$@"
elif [ -d "${SCRIPT_DIR}/web" ] && [ -f "${SCRIPT_DIR}/web/package.json" ]; then
  exec "${SCRIPT_DIR}/web/run_web.sh" "$@"
else
  echo "[ERRO] Diretório do frontend não encontrado." >&2
  exit 1
fi
