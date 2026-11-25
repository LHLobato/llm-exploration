#!/bin/bash
#
# Uso:
#   ./script.sh                              # usa LLM_TYPE e TAB_TYPE padrões abaixo
#   ./script.sh --llm llama --tab xgboost
#   ./script.sh --llm bert --tab mlp
#   ./script.sh --llm bert --tab xgboost --load_meta

GREEN='\033[1;32m'
BLUE='\033[1;34m'
YELLOW='\033[1;33m'
CYAN='\033[1;36m'
RED='\033[1;31m'
NC='\033[0m'

LLM_TYPE="bert"
TAB_TYPE="xgboost"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --llm)
            LLM_TYPE="$2"
            shift 2
            ;;
        --tab)
            TAB_TYPE="$2"
            shift 2
            ;;
        --load_meta)
            EXTRA_ARGS+=(--load_meta)
            shift
            ;;
        *)
            echo -e "${RED}[ERRO] Argumento desconhecido: $1${NC}"
            echo "Uso: $0 [--llm llama|bert] [--tab xgboost|mlp] [--load_meta]"
            exit 1
            ;;
    esac
done

clear
echo -e "${BLUE}======================================================${NC}"
echo -e "${CYAN}     Domain Ensemble - Pipeline de Avaliação    ${NC}"
echo -e "${BLUE}======================================================${NC}\n"

echo -e "${YELLOW}[INFO] Carregando caminhos dos modelos e datasets...${NC}"

CNN_PATH="/home/jovyan/novo-reshaping/saved_models/FastViT/FastViT-GADF-42-Domain-Custom_20.pth"
XGB_PATH="/home/jovyan/novo-reshaping/image_generation/outputs/outputs/joblib/xgboost_seed42.joblib"
MLP_PATH="../mlp-test/training_results/models/best_mlp.pt"
TRAIN_PATH="/home/jovyan/novo-reshaping/images/Domain-Custom/GADF_state0/val/"
TEST_PATH="/home/jovyan/novo-reshaping/images/Domain-Custom/GADF_state0/test/"

# Modelos de texto (ajuste os caminhos conforme o checkpoint desejado)
LLAMA_PATH="../models/Llama/domain-enriched-tokenized-1B/best"
LLAMA_BASE="meta-llama/Llama-3.2-1B-Instruct"
BERT_PATH="../models/BERT-Base/domain-enriched-tokenized-1B/"
BERT_BASE=""   # só necessário se BERT_PATH for um adapter PEFT sem base_model_name_or_path

case "$LLM_TYPE" in
    llama)
        LLM_PATH="$LLAMA_PATH"
        LLM_BASE="$LLAMA_BASE"
        LLM_LABEL="Llama 3.2"
        ;;
    bert|bert-base)
        LLM_TYPE="bert"
        LLM_PATH="$BERT_PATH"
        LLM_BASE="$BERT_BASE"
        LLM_LABEL="BERT-Base"
        ;;
    *)
        echo -e "${RED}[ERRO] --llm deve ser 'llama' ou 'bert' (recebido: '$LLM_TYPE').${NC}"
        exit 1
        ;;
esac

case "$TAB_TYPE" in
    xgboost|xgb)
        TAB_TYPE="xgboost"
        TAB_PATH="$XGB_PATH"
        TAB_LABEL="XGBoost"
        ;;
    mlp)
        TAB_PATH="$MLP_PATH"
        TAB_LABEL="MLP"
        ;;
    *)
        echo -e "${RED}[ERRO] --tab deve ser 'xgboost' ou 'mlp' (recebido: '$TAB_TYPE').${NC}"
        exit 1
        ;;
esac

# Meta-modelo separado por combinação de modelos (os coeficientes não são intercambiáveis).
META_PATH="../models/meta_model_${LLM_TYPE}_${TAB_TYPE}.joblib"
SCALER_PATH="../models/tabular_scaler.joblib"

echo -e "  🔹 ${GREEN}Vision Model (FastViT - GADF):${NC} $CNN_PATH"
echo -e "  🔹 ${GREEN}Tabular Model (${TAB_LABEL}):${NC}       $TAB_PATH"
echo -e "  🔹 ${GREEN}Text Model (${LLM_LABEL}):${NC}  $LLM_PATH"
echo -e "  🔹 ${GREEN}Meta-modelo:${NC}                   $META_PATH"
echo -e "  🔹 ${GREEN}Tabular Scaler:${NC}                $SCALER_PATH"
echo -e "  🔹 ${GREEN}Imagens (Validação):${NC}           $TRAIN_PATH"
echo -e "  🔹 ${GREEN}Imagens (Teste):${NC}               $TEST_PATH\n"

CMD=(python test.py
    --train_img_path "$TRAIN_PATH"
    --test_img_path "$TEST_PATH"
    --llm_type "$LLM_TYPE"
    --llm_path "$LLM_PATH"
    --cnn_path "$CNN_PATH"
    --tab_type "$TAB_TYPE"
    --tab_path "$TAB_PATH"
    --text_max_len 200
    --meta_path "$META_PATH"
    --scaler_path "$SCALER_PATH"
)

if [ -n "$LLM_BASE" ]; then
    CMD+=(--llm_base_model "$LLM_BASE")
fi
CMD+=("${EXTRA_ARGS[@]}")

echo -e "${YELLOW}[INFO] Iniciando a execução do script Python...${NC}\n"
"${CMD[@]}"

if [ $? -eq 0 ]; then
    echo -e "\n${GREEN}[SUCESSO] Teste concluído sem erros!${NC}"
else
    echo -e "\n${RED}[ERRO] Ocorreu um problema durante a execução do script. Verifique os logs acima. ❌${NC}"
fi
