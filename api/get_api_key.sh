#!/usr/bin/env bash
# =============================================================================
# get_api_key.sh — Credencia um usuário na Domain Detection API e gera a API_KEY
#
# Uso:
#   source ./get_api_key.sh        # Exporta $API_KEY e $TOKEN no terminal atual
#   ./get_api_key.sh               # Imprime a chave e salva em .api_key
# =============================================================================

set -euo pipefail

BASE_URL="${API_URL:-http://localhost:8000}"
TS="$(date +%s)"
USERNAME="${API_USERNAME:-user_${TS}}"
EMAIL="${API_EMAIL:-${USERNAME}@teste.com}"
PASSWORD="${API_PASSWORD:-StrongPassword!123}"
BIRTH_DATE="${API_BIRTH_DATE:-1998-05-10}"
KEY_NAME="${API_KEY_NAME:-chave-local-${TS}}"

echo "[1/4] Cadastrando usuário '${USERNAME}' (${EMAIL}) em ${BASE_URL}..."
SIGNUP_HTTP=$(curl -s -o /tmp/dmd_signup.json -w "%{http_code}" \
  -X POST "${BASE_URL}/v1/auth/signup" \
  -H "Content-Type: application/json" \
  -d "{
    \"username\": \"${USERNAME}\",
    \"first_name\": \"Luis\",
    \"last_name\": \"Lobato\",
    \"birth_date\": \"${BIRTH_DATE}\",
    \"email\": \"${EMAIL}\",
    \"password\": \"${PASSWORD}\"
  }")

if [[ "${SIGNUP_HTTP}" != "200" && "${SIGNUP_HTTP}" != "201" && "${SIGNUP_HTTP}" != "202" ]]; then
  echo "[ERRO] Falha no cadastro (HTTP ${SIGNUP_HTTP}): $(cat /tmp/dmd_signup.json)" >&2
  return 1 2>/dev/null || exit 1
fi

echo "[2/4] Obtendo código OTP de desenvolvimento..."
OTP=$(curl -s "${BASE_URL}/v1/auth/dev/otp?email=${EMAIL}" | python3 -c "import sys,json; print(json.load(sys.stdin).get('otp') or '')")

if [[ -z "${OTP}" ]]; then
  echo "[ERRO] Não foi possível obter o OTP para ${EMAIL}." >&2
  return 1 2>/dev/null || exit 1
fi
echo "      OTP obtido: ${OTP}"

echo "[3/4] Confirmando OTP e gerando sessão JWT..."
TOKEN=$(curl -s -X POST "${BASE_URL}/v1/auth/signup/verify" \
  -H "Content-Type: application/json" \
  -d "{\"email\": \"${EMAIL}\", \"token\": \"${OTP}\"}" | python3 -c "import sys,json; print(json.load(sys.stdin).get('access_token') or '')")

if [[ -z "${TOKEN}" ]]; then
  echo "[ERRO] Falha ao validar OTP e obter access_token." >&2
  return 1 2>/dev/null || exit 1
fi

echo "[4/4] Gerando chave de API (${KEY_NAME})..."
API_KEY=$(curl -s -X POST "${BASE_URL}/v1/keys" \
  -H "Authorization: Bearer ${TOKEN}" \
  -H "Content-Type: application/json" \
  -d "{\"name\": \"${KEY_NAME}\"}" | python3 -c "import sys,json; print(json.load(sys.stdin).get('key') or '')")

if [[ -z "${API_KEY}" ]]; then
  echo "[ERRO] Falha ao gerar a chave de API." >&2
  return 1 2>/dev/null || exit 1
fi

export TOKEN
export API_KEY
echo "${API_KEY}" > "$(dirname "${BASH_SOURCE[0]}")/.api_key"

echo ""
echo "================================================================="
echo "Credenciamento concluído com sucesso!"
echo "API_KEY=${API_KEY}"
echo "Salva em: $(dirname "${BASH_SOURCE[0]}")/.api_key"
echo "================================================================="
echo "Dica: rode 'source ./get_api_key.sh' para já exportar \$API_KEY no seu terminal."
