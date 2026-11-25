#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Configuração dos caminhos dos CSVs (atualize aqui conforme necessário)
# ==============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TRAIN_PATH="${TRAIN_PATH:-${REPO_ROOT}/data/acme/train.csv}"
VAL_PATH="${VAL_PATH:-${REPO_ROOT}/data/acme/val.csv}"
TEST_PATH="${TEST_PATH:-${REPO_ROOT}/data/acme/test.csv}"

LABEL_COL="${LABEL_COL:-malicious}"
RANDOM_STATE="${RANDOM_STATE:-42}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/outputs}"
RESULTS_CSV="${RESULTS_CSV:-${OUTPUT_DIR}/tabular_results.csv}"

# Lista dos 9 classificadores avaliados por padrão:
#   random_forest, extra_trees, xgboost, hist_gradient_boosting,
#   adaboost, decision_tree, logistic_regression, knn, naive_bayes
MODELS=(
    "random_forest"
    "extra_trees"
    "xgboost"
    "hist_gradient_boosting"
    "adaboost"
    "decision_tree"
    "logistic_regression"
    "knn"
    "naive_bayes"
)

echo "=============================================================================="
echo " Iniciando Benchmark Tabular (9 Classificadores)"
echo "------------------------------------------------------------------------------"
echo " TRAIN_PATH  : ${TRAIN_PATH}"
echo " VAL_PATH    : ${VAL_PATH}"
echo " TEST_PATH   : ${TEST_PATH}"
echo " LABEL_COL   : ${LABEL_COL}"
echo " OUTPUT_DIR  : ${OUTPUT_DIR}"
echo " RESULTS_CSV : ${RESULTS_CSV}"
echo "=============================================================================="

python3 "${SCRIPT_DIR}/train_tabular_models.py" \
    --train_path "${TRAIN_PATH}" \
    --val_path "${VAL_PATH}" \
    --test_path "${TEST_PATH}" \
    --label_col "${LABEL_COL}" \
    --random_state "${RANDOM_STATE}" \
    --output_dir "${OUTPUT_DIR}" \
    --results_csv "${RESULTS_CSV}" \
    --models "${MODELS[@]}"
