#!/usr/bin/env python3
"""
Benchmark de 9 Classificadores Tabulares Isolados para Detecção de Domínios Maliciosos.

Recebe 3 caminhos de CSV (--train_path, --val_path, --test_path):
- Faz drop de "malicious" (usada como y) e "name" (além de colunas não numéricas).
- Faz .fit() no conjunto de treino (train_path).
- Avalia no conjunto de validação (val_path) e no conjunto de teste (test_path).
- Salva cada modelo treinado em .joblib (incluindo o scaler dentro de um Pipeline quando aplicável).
- Registra as métricas (roc_auc, accuracy, f1_score, precision, recall, tempos e caminho do joblib)
  em um arquivo CSV consolidado.
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


COLS_TO_DROP = ["malicious", "name", "prompt", "image_path", "label"]


def tprint(*args: Any, **kwargs: Any) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{timestamp} |", *args, **kwargs, flush=True)


def load_xy(csv_path: str, label_col: str = "malicious") -> tuple[pd.DataFrame, np.ndarray]:
    """
    Carrega um CSV, extrai `y = df[label_col]`, remove `malicious` e `name`
    (e quaisquer colunas textuais extras como `prompt` ou `image_path`) e retorna `(X, y)`.
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Arquivo CSV não encontrado: {csv_path}")

    df = pd.read_csv(csv_path, index_col=False)
    if label_col not in df.columns:
        raise ValueError(
            f"Coluna de label '{label_col}' não encontrada em '{csv_path}'. "
            f"Colunas disponíveis: {list(df.columns)}"
        )

    y = df[label_col].astype(int).to_numpy()

    # Drop explícito em "malicious" e "name" (+ colunas não tabulares se existirem)
    drop_cols = [c for c in COLS_TO_DROP if c in df.columns]
    if label_col not in drop_cols:
        drop_cols.append(label_col)

    x_df = df.drop(columns=drop_cols, errors="ignore")
    x_df = x_df.select_dtypes(include=["number"]).copy()

    # Preenche eventuais NaNs residuais com 0.0 para não quebrar modelos lineares/KNN/GNB
    if x_df.isnull().any().any():
        x_df = x_df.fillna(0.0)

    return x_df, y


def build_models(random_state: int = 42) -> dict[str, Any]:
    """
    Retorna os 9 classificadores tabulares isolados com hiperparâmetros robustos
    (sem grid search). Modelos sensíveis à escala usam `Pipeline` com `StandardScaler`
    ou `MinMaxScaler` embutido para que o `.joblib` salvo já seja autossuficiente.
    """
    models: dict[str, Any] = {
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=500,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=500,
            max_depth=12,
            learning_rate=0.05,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=random_state,
        ),
        "adaboost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=3, random_state=random_state),
            n_estimators=300,
            learning_rate=0.1,
            random_state=random_state,
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=random_state,
        ),
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        penalty="l2",
                        solver="lbfgs",
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "knn": Pipeline(
            [
                ("scaler", MinMaxScaler()),
                (
                    "clf",
                    KNeighborsClassifier(
                        n_neighbors=7,
                        weights="distance",
                        algorithm="auto",
                        leaf_size=60,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "naive_bayes": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", GaussianNB(var_smoothing=1e-8)),
            ]
        ),
    }

    if HAS_XGBOOST:
        models["xgboost"] = XGBClassifier(
            n_estimators=800,
            max_depth=10,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            gamma=0.2,
            reg_alpha=0.01,
            reg_lambda=1.0,
            tree_method="hist",
            eval_metric="auc",
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        tprint("[AVISO] Pacote 'xgboost' não encontrado no ambiente; pulando modelo 'xgboost'.")

    return models


def evaluate_split(
    model: Any,
    x_data: pd.DataFrame,
    y_true: np.ndarray,
) -> dict[str, float]:
    """Calcula roc_auc, accuracy, f1_score, precision, recall e tempo de inferência."""
    t0 = time.perf_counter()
    y_pred = model.predict(x_data)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(x_data)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(x_data)
        y_prob = 1.0 / (1.0 + np.exp(-np.clip(scores, -50, 50)))
    else:
        y_prob = y_pred.astype(float)
    infer_time_s = time.perf_counter() - t0

    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = 0.5

    return {
        "roc_auc": round(auc, 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "infer_time_s": round(infer_time_s, 4),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Treina e avalia 9 modelos tabulares isolados em train/val/test."
    )
    parser.add_argument("--train_path", type=str, required=True, help="Caminho para o CSV de treino")
    parser.add_argument("--val_path", type=str, required=True, help="Caminho para o CSV de validação")
    parser.add_argument("--test_path", type=str, required=True, help="Caminho para o CSV de teste")
    parser.add_argument(
        "--label_col",
        type=str,
        default="malicious",
        help="Nome da coluna alvo (padrão: malicious)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="Diretório raiz onde serão salvos os .joblib e o CSV de métricas",
    )
    parser.add_argument(
        "--results_csv",
        type=str,
        default=None,
        help="Caminho explícito para o CSV de resultados (padrão: <output_dir>/tabular_results.csv)",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Seed para reprodutibilidade dos classificadores (padrão: 42)",
    )
    parser.add_argument(
        "--models",
         nargs="*",
        default=None,
        help="Subconjunto opcional de modelos para rodar (padrão: todos os 9)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    out_dir = Path(args.output_dir)
    joblib_dir = out_dir / "joblib"
    joblib_dir.mkdir(parents=True, exist_ok=True)
    results_csv_path = (
        Path(args.results_csv) if args.results_csv else (out_dir / "tabular_results.csv")
    )
    results_csv_path.parent.mkdir(parents=True, exist_ok=True)

    tprint(f"Carregando train: {args.train_path}")
    x_train, y_train = load_xy(args.train_path, label_col=args.label_col)

    tprint(f"Carregando val:   {args.val_path}")
    x_val, y_val = load_xy(args.val_path, label_col=args.label_col)

    tprint(f"Carregando test:  {args.test_path}")
    x_test, y_test = load_xy(args.test_path, label_col=args.label_col)

    # Garante que val e test tenham exatamente as mesmas colunas e na mesma ordem do train
    feature_cols = list(x_train.columns)
    x_val = x_val[feature_cols]
    x_test = x_test[feature_cols]

    tprint(
        f"Shapes carregados -> "
        f"train={x_train.shape}, val={x_val.shape}, test={x_test.shape} "
        f"({len(feature_cols)} atributos numéricos)"
    )

    all_models = build_models(random_state=args.random_state)
    if args.models:
        selected_names = [m for m in args.models if m in all_models]
        if not selected_names:
            raise ValueError(
                f"Nenhum dos modelos informados ({args.models}) é válido. "
                f"Opções disponíveis: {list(all_models.keys())}"
            )
    else:
        selected_names = list(all_models.keys())

    rows: list[dict[str, Any]] = []

    for idx, model_name in enumerate(selected_names, start=1):
        clf = all_models[model_name]
        tprint(f"[{idx}/{len(selected_names)}] Treinando '{model_name}' no conjunto TRAIN...")

        t_start = time.perf_counter()
        clf.fit(x_train, y_train)
        train_time_s = round(time.perf_counter() - t_start, 4)

        # Salva o objeto joblib do modelo treinado
        joblib_path = joblib_dir / f"{model_name}_seed{args.random_state}.joblib"
        joblib.dump(clf, joblib_path)
        tprint(f"  -> Modelo salvo em: {joblib_path} (treino: {train_time_s:.2f}s)")

        # Avaliação no conjunto de Validação (VAL) e Teste (TEST)
        val_metrics = evaluate_split(clf, x_val, y_val)
        test_metrics = evaluate_split(clf, x_test, y_test)

        tprint(
            f"  -> [VAL]  ROC-AUC={val_metrics['roc_auc']:.4f} | "
            f"Acc={val_metrics['accuracy']:.4f} | "
            f"F1={val_metrics['f1_score']:.4f} | "
            f"Prec={val_metrics['precision']:.4f} | "
            f"Rec={val_metrics['recall']:.4f}"
        )
        tprint(
            f"  -> [TEST] ROC-AUC={test_metrics['roc_auc']:.4f} | "
            f"Acc={test_metrics['accuracy']:.4f} | "
            f"F1={test_metrics['f1_score']:.4f} | "
            f"Prec={test_metrics['precision']:.4f} | "
            f"Rec={test_metrics['recall']:.4f}"
        )

        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model": model_name,
            "random_state": args.random_state,
            "n_features": len(feature_cols),
            "train_samples": len(x_train),
            "val_samples": len(x_val),
            "test_samples": len(x_test),
            # Métricas principais no conjunto de TESTE
            "roc_auc": test_metrics["roc_auc"],
            "accuracy": test_metrics["accuracy"],
            "f1_score": test_metrics["f1_score"],
            "precision": test_metrics["precision"],
            "recall": test_metrics["recall"],
            "f1_macro": test_metrics["f1_macro"],
            "precision_macro": test_metrics["precision_macro"],
            "recall_macro": test_metrics["recall_macro"],
            # Métricas no conjunto de VALIDAÇÃO
            "val_roc_auc": val_metrics["roc_auc"],
            "val_accuracy": val_metrics["accuracy"],
            "val_f1_score": val_metrics["f1_score"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            # Tempos e artefato .joblib
            "train_time_s": train_time_s,
            "test_infer_time_s": test_metrics["infer_time_s"],
            "joblib_path": str(joblib_path.resolve()),
        }
        rows.append(row)

        # Salva incrementalmente a cada modelo concluído para não perder resultados se interrompido
        df_out = pd.DataFrame(rows)
        df_out.to_csv(results_csv_path, index=False)

    tprint("=" * 80)
    tprint(f"Benchmark finalizado! Resultados salvos em: {results_csv_path}")
    tprint(f"Modelos .joblib salvos em: {joblib_dir}")


if __name__ == "__main__":
    main()
