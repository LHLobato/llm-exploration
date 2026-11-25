import json
from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import MinMaxScaler

from data import load_dataset_from_disk
from multimodal import COLS_TO_DROP, Domain_Ensemble, tprint

parser = ArgumentParser()
parser.add_argument("--train_img_path", type=str, required=True, help="Diretório de imagens GADF de validação (treino do meta-modelo)")
parser.add_argument("--test_img_path", type=str, required=True, help="Diretório de imagens GADF de teste")
parser.add_argument("--llm_path", type=str, required=True, help="Caminho para o checkpoint/adapter do LLM")
parser.add_argument("--cnn_path", type=str, required=True, help="Caminho para o checkpoint (.pth) do FastViT treinado com GADF")
parser.add_argument("--tab_path", type=str, required=True, help="Caminho para o modelo tabular: .joblib (XGBoost) ou .pt/.pth (MLP)")
parser.add_argument(
    "--tab_type",
    type=str,
    default="xgboost",
    choices=["xgboost", "xgb", "mlp"],
    help="Família do modelo tabular: 'xgboost' (.joblib) ou 'mlp' (MultiLayerPerceptron .pt/.pth).",
)
parser.add_argument("--val_csv", type=str, default="../data/acme/val.csv", help="CSV do conjunto de validação")
parser.add_argument("--test_csv", type=str, default="../data/acme/test.csv", help="CSV do conjunto de teste")
parser.add_argument(
    "--train_csv",
    type=str,
    default="../data/acme/train.csv",
    help="CSV do conjunto de treino (usado para ajustar o MinMaxScaler da MLP com a mesma escala do treino)",
)
parser.add_argument("--vision_model", type=str, default="fastvit_t8", help="Variante do modelo de visão no timm (padrão: fastvit_t8)")
parser.add_argument("--img_size", type=int, default=224, help="Resolução de entrada do FastViT (padrão: 224)")
parser.add_argument(
    "--vision_pos_idx",
    type=int,
    default=0,
    choices=[0, 1],
    help="Índice da classe 'malicious' na saída do modelo de visão. "
         "Com ImageFolder e pastas {malicious, normal}, a ordem alfabética dá malicious=0 (padrão: 0).",
)
parser.add_argument("--no_quantize_llm", action="store_true", help="Carrega o Llama sem quantização NF4 (padrão: quantizado em 4 bits). Ignorado para BERT.")
parser.add_argument(
    "--llm_type",
    type=str,
    default="llama",
    choices=["llama", "bert"],
    help="Família do modelo de texto: 'llama' (Llama 3.2 + adapter) ou 'bert' (BERT/distilBERT/DEBERTa/ModernBERT).",
)
parser.add_argument(
    "--llm_base_model",
    type=str,
    default=None,
    help="Modelo base para aplicar o adapter PEFT (se --llm_path for um adapter). "
         "Padrão: base_model_name_or_path do adapter_config.json.",
)
parser.add_argument("--text_max_len", type=int, default=200, help="max_length da tokenização do texto (treino usou 200).")
parser.add_argument("--meta_path", type=str, default="meta_model.joblib", help="Onde salvar (ou carregar, com --load_meta) o meta-modelo de stacking")
parser.add_argument("--load_meta", action="store_true", help="Carrega o meta-modelo de --meta_path em vez de treiná-lo")
parser.add_argument(
    "--scaler_path",
    type=str,
    default="../models/tabular_scaler.joblib",
    help="Onde salvar (ou carregar automaticamente, se já existir) o MinMaxScaler ajustado no train.csv para uso na inferência",
)
parser.add_argument(
    "--fit_scaler",
    action="store_true",
    help="Força o reajuste (fit) e salvamento do MinMaxScaler a partir de --train_csv mesmo se --scaler_path já existir",
)
args = parser.parse_args()

# O Python não expande "~" automaticamente em caminhos.
for _attr in ("train_img_path", "test_img_path", "llm_path", "cnn_path", "tab_path", "train_csv", "val_csv", "test_csv", "meta_path", "scaler_path"):
    setattr(args, _attr, str(Path(getattr(args, _attr)).expanduser()))


def evaluate_and_log(name: str, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    auc = roc_auc_score(y_true, y_prob)

    tprint("=" * 70)
    tprint(f"[{name}]")
    tprint(
        f"  Accuracy: {acc:.4f} | ROC-AUC: {auc:.4f} | "
        f"F1: {f1:.4f} (Macro: {f1_macro:.4f}) | "
        f"Precision: {prec:.4f} | Recall: {rec:.4f}"
    )
    print(classification_report(y_true, y_pred, digits=4))

    if auc < 0.5:
        tprint(
            f"  [ALERTA] ROC-AUC < 0.5 em '{name}': as probabilidades parecem invertidas "
            f"(AUC com a classe trocada seria {1 - auc:.4f}). Verifique o índice da classe positiva."
        )

    return {
        "method": name,
        "accuracy": acc,
        "roc_auc": auc,
        "f1": f1,
        "f1_macro": f1_macro,
        "precision": prec,
        "recall": rec,
    }


def check_labels(df: pd.DataFrame, split: str) -> pd.DataFrame:
    """
    Valida os rótulos do split:
      - remove amostras com label -1 (pasta de imagem não reconhecida por data.py)
      - compara o rótulo da pasta da imagem ('label') com o do CSV ('malicious')
      - avisa sobre nomes de domínio duplicados (junção muitos-para-muitos no merge)
    """
    n_unknown = int((df["label"] == -1).sum())
    if n_unknown:
        tprint(f"[ALERTA] {split}: {n_unknown} amostras com label -1 (pasta desconhecida) foram removidas.")
        df = df[df["label"] != -1].copy()

    if "malicious" in df.columns:
        mismatch = int((df["label"].astype(int) != df["malicious"].astype(int)).sum())
        if mismatch:
            tprint(
                f"[ALERTA] {split}: {mismatch} amostras ({mismatch / len(df):.2%}) com rótulo da pasta "
                "da imagem diferente da coluna 'malicious' do CSV. As métricas usam 'label'."
            )

    n_dup = int(df["name"].duplicated().sum())
    if n_dup:
        tprint(
            f"[ALERTA] {split}: {n_dup} domínios repetidos após o merge imagem↔CSV "
            "(o mesmo domínio pesa mais de uma vez nas métricas e no meta-modelo)."
        )

    counts = df["label"].value_counts().to_dict()
    tprint(f"[DATA] {split}: {len(df)} amostras | distribuição de classes = {counts}")
    return df


def load_or_fit_scaler(scaler_path: Path, train_csv_path: Path, fallback_df: pd.DataFrame, force_fit: bool = False):
    """
    Carrega o MinMaxScaler salvo em `scaler_path` (evitando reler train.csv e retreinar a cada execução).
    Caso ainda não exista (ou `force_fit=True`), ajusta no `train_csv` e salva em `.joblib` e `.json`
    para reutilização direta na inferência.
    """
    if scaler_path.is_file() and not force_fit:
        tprint(f"[SCALER] Carregando MinMaxScaler salvo em '{scaler_path}'...")
        data = joblib.load(scaler_path)
        if isinstance(data, dict) and "scaler" in data and "feature_cols" in data:
            return data["scaler"], list(data["feature_cols"])
        # Caso o arquivo contenha o objeto MinMaxScaler diretamente
        feature_cols = (
            list(data.feature_names_in_)
            if hasattr(data, "feature_names_in_")
            else [c for c in fallback_df.columns if c not in COLS_TO_DROP]
        )
        return data, feature_cols

    if train_csv_path.is_file():
        tprint(f"[SCALER] Ajustando MinMaxScaler em '{train_csv_path}' (1ª vez) e salvando para inferência...")
        raw_train_df = pd.read_csv(train_csv_path, index_col=False)
        feature_cols = [c for c in raw_train_df.columns if c not in COLS_TO_DROP]
        scaler = MinMaxScaler()
        scaler.fit(raw_train_df[feature_cols])
        del raw_train_df
    else:
        tprint(
            f"[ALERTA] '{train_csv_path}' não encontrado! Ajustando MinMaxScaler no val_csv "
            "(isso pode alterar o min/max em relação ao treino)."
        )
        feature_cols = [c for c in fallback_df.columns if c not in COLS_TO_DROP]
        scaler = MinMaxScaler()
        scaler.fit(fallback_df[feature_cols])

    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols}, scaler_path)
    tprint(f"[SAVE] MinMaxScaler salvo em '{scaler_path}'")

    json_path = scaler_path.with_suffix(".json")
    json_path.write_text(
        json.dumps(
            {
                "feature_cols": feature_cols,
                "data_min": [float(x) for x in scaler.data_min_],
                "data_max": [float(x) for x in scaler.data_max_],
                "scale": [float(x) for x in scaler.scale_],
                "min": [float(x) for x in scaler.min_],
            },
            indent=2,
        )
    )
    tprint(f"[SAVE] MinMaxScaler (JSON portátil para inferência) salvo em '{json_path}'")
    return scaler, feature_cols


def main():
    tprint("[DATA] Carregando CSVs de validação e teste...")
    domain_df = pd.read_csv(args.val_csv, index_col=False)
    domain_test_df = pd.read_csv(args.test_csv, index_col=False)

    # Garante que o MinMaxScaler esteja salvo em disco (tanto para MLP quanto para a pipeline de inferência/GADF com XGBoost),
    # carregando-o instantaneamente se já existir para não precisar reler o train.csv nem reajustá-lo.
    tab_type_norm = "xgboost" if args.tab_type.lower() in ("xgboost", "xgb") else "mlp"
    scaler, tab_feature_cols = load_or_fit_scaler(
        scaler_path=Path(args.scaler_path),
        train_csv_path=Path(args.train_csv),
        fallback_df=domain_df,
        force_fit=args.fit_scaler,
    )

    if tab_type_norm == "mlp":
        tprint(f"[DATA] Aplicando MinMaxScaler ({len(tab_feature_cols)} features) para a MLP...")
        domain_df[tab_feature_cols] = scaler.transform(domain_df[tab_feature_cols])
        domain_test_df[tab_feature_cols] = scaler.transform(domain_test_df[tab_feature_cols])

    train_df = load_dataset_from_disk(args.train_img_path, domain_df)
    test_df = load_dataset_from_disk(args.test_img_path, domain_test_df)

    tprint(f"[DATA] val: CSV={len(domain_df)} | pareado={len(train_df)} | "
           f"test: CSV={len(domain_test_df)} | pareado={len(test_df)}")

    train_df = check_labels(train_df, "val")
    test_df = check_labels(test_df, "test")

    overlap = set(train_df["name"]) & set(test_df["name"])
    if overlap:
        tprint(f"[ALERTA] {len(overlap)} domínios aparecem em val E test (vazamento entre meta-treino e teste).")

    train_prompts = train_df["prompt"].values
    test_prompts = test_df["prompt"].values

    train_labels = train_df["label"].values
    test_labels = test_df["label"].values

    ensemble = Domain_Ensemble(
        cnn_path=args.cnn_path,
        tab_path=args.tab_path,
        llm_path=args.llm_path,
        vision_model_name=args.vision_model,
        img_size=args.img_size,
        vision_pos_idx=args.vision_pos_idx,
        quantize_llm=not args.no_quantize_llm,
        llm_type=args.llm_type,
        llm_base_model=args.llm_base_model,
        text_max_len=args.text_max_len,
        tab_type=tab_type_norm,
        tab_feature_cols=tab_feature_cols,
    )
    text_label = ensemble.text_model_label
    tab_label = ensemble.tab_model_label

    # 1. Ajusta o meta-modelo de Stacking (LogisticRegression) no conjunto de validação
    #    e o salva em disco (ou carrega um meta-modelo já salvo com --load_meta)
    if args.load_meta:
        ensemble.load_meta(args.meta_path)
    else:
        ensemble.fit(
            train_df["image_path"].tolist(),
            train_df,
            train_prompts,
            train_labels,
        )
        ensemble.save_meta(args.meta_path)

    # 2. Extrai as predições base no conjunto de teste uma única vez
    tprint("[TEST] Extraindo predições dos modelos base no conjunto de teste...")
    base_preds_test = ensemble._get_base_predictions(
        test_df["image_path"].tolist(),
        test_df,
        test_prompts,
    )
    p_vision, p_llm, p_tab = base_preds_test

    tprint(f"[TEST] Tamanhos: vision={len(p_vision)} | llm={len(p_llm)} | tab={len(p_tab)} | labels={len(test_labels)}")

    # 3. Avalia os modelos base isoladamente para referência
    tprint("[EVAL] Desempenho individual dos modelos base no conjunto de teste:")
    evaluate_and_log(
        f"Base: Vision ({args.vision_model} - GADF)",
        test_labels,
        (p_vision.ravel() >= 0.5).astype(int),
        p_vision.ravel(),
    )
    evaluate_and_log(
        f"Base: Text ({text_label})",
        test_labels,
        (p_llm.ravel() >= 0.5).astype(int),
        p_llm.ravel(),
    )
    evaluate_and_log(
        f"Base: Tabular ({tab_label})",
        test_labels,
        (p_tab.ravel() >= 0.5).astype(int),
        p_tab.ravel(),
    )

    # 4. Avalia Ensemble via Stacking sobre Probabilidades (LogisticRegression)
    stacking_preds = ensemble.predict(method="stacking", base_preds=base_preds_test)
    stacking_proba = ensemble.predict_proba(method="stacking", base_preds=base_preds_test)[:, 1]
    evaluate_and_log("Ensemble: Stacking - Probabilities (LogisticRegression)", test_labels, stacking_preds, stacking_proba)

    tprint("[STACKING (PROBS) META-MODEL COEFFICIENTS]:")
    # Ordem em np.hstack((p_vision, p_llm, p_tabular)) em multimodal.py
    feature_names = ["FastViT (GADF)", text_label, tab_label]
    coefs = ensemble.clf.coef_[0]
    for name, coef in zip(feature_names, coefs):
        tprint(f"  {name}: {coef:.4f}")
    tprint(f"  Intercept: {ensemble.clf.intercept_[0]:.4f}")

    # 5. Avalia Ensemble via Stacking sobre Logits / Log-Odds (LogisticRegression)
    stacking_logits_preds = ensemble.predict(method="stacking_logits", base_preds=base_preds_test)
    stacking_logits_proba = ensemble.predict_proba(method="stacking_logits", base_preds=base_preds_test)[:, 1]
    evaluate_and_log(
        f"Ensemble: Stacking - Logits (thr={ensemble.best_threshold_logits:.3f})",
        test_labels,
        stacking_logits_preds,
        stacking_logits_proba,
    )

    tprint("[STACKING (LOGITS) META-MODEL COEFFICIENTS]:")
    coefs_logits = ensemble.clf_logits.coef_[0]
    for name, coef in zip(feature_names, coefs_logits):
        tprint(f"  {name}: {coef:.4f}")
    tprint(f"  Intercept: {ensemble.clf_logits.intercept_[0]:.4f}")

    # 5. Avalia Ensemble via Soft Voting (média das probabilidades)
    soft_preds = ensemble.predict(method="soft_voting", base_preds=base_preds_test)
    soft_proba = ensemble.predict_proba(method="soft_voting", base_preds=base_preds_test)[:, 1]
    evaluate_and_log("Ensemble: Soft Voting", test_labels, soft_preds, soft_proba)

    # 6. Avalia Ensemble via Hard Voting (voto majoritário das classes)
    hard_preds = ensemble.predict(method="hard_voting", base_preds=base_preds_test)
    hard_proba = ensemble.predict_proba(method="hard_voting", base_preds=base_preds_test)[:, 1]
    evaluate_and_log("Ensemble: Hard Voting", test_labels, hard_preds, hard_proba)


if __name__ == "__main__":
    main()