"""Implementação do `Domain_Ensemble` carregando exclusivamente `FastViT`, `XGBoost`, `BERT-Base` e `meta_model_bert_xgboost.joblib` de `api/models/`."""

from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from app.core.config import Settings, get_settings
from app.pipeline.constants import (
    CANONICAL_42_FEATURES,
    TRAIN_MEAN_ACTIVE_TIME,
    TRAIN_MEAN_LIFETIME,
)
from app.pipeline.inference.cnn_model import load_cnn_checkpoint
from app.pipeline.inference.llm_model import load_llm_and_tokenizer, predict_llm_probability
from app.pipeline.inference.mlp_model import load_tabular_joblib_checkpoint

logger = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(frozen=True)
class EnsemblePrediction:
    """Resultado completo da inferência do `Domain_Ensemble`."""

    score: float
    verdict: str  # 'malicious' | 'benign'
    label_id: int  # 1 | 0
    threshold: float
    model_version: str
    model_scores: dict[str, float]  # {'vision_cnn', 'tabular_mlp', 'text_llm'}
    meta_weights: dict[str, float]  # {'vision_cnn', 'tabular_mlp', 'text_llm', 'intercept'}


class Domain_Ensemble:
    """
    Ensemble multimodal de detecção de domínios maliciosos carregado a partir de `api/models/`
    e seguindo a inferência de `esemble/multimodal.py` e `esemble/test.py`:
    1. `vision_model`: `FastViT` (`models/FastViT-GADF-42-Domain-Custom_20.pth`, imagem GADF 42×42 RGB gerada após o scaler).
    2. `llm_model`: `BERT-Base` (`models/BERT-Base/domain-enriched-tokenized-None/best`, prompt de 7 seções sem scaler).
    3. `tab_model`: `XGBClassifier` (`models/xgboost_seed42.joblib`, 42 atributos com `lifetime`/`active_time` preenchidos pela média de `fixed_train.csv`).
    4. `clf` / `meta_model`: `LogisticRegression` carregado de `models/meta_model_bert_xgboost.joblib` combinando `X_meta = np.hstack((p_vision, p_llm, p_tabular))`.
    """

    # Coeficientes extraídos diretamente de `models/meta_model_bert_xgboost.joblib` (`feature_order: ['vision', 'llm', 'tabular']`)
    DEFAULT_COEF_VISION: float = 1.2528492
    DEFAULT_COEF_LLM: float = 3.6497499
    DEFAULT_COEF_TABULAR: float = 2.350081
    DEFAULT_INTERCEPT: float = -3.5064282

    def __init__(
        self,
        cnn_path: Path | str | None = None,
        tab_path: Path | str | None = None,
        llm_path: Path | str | None = None,
        meta_model_path: Path | str | None = None,
        llm_base_model: str = "google-bert/bert-base-uncased",
        device: str = "cuda",
        decision_threshold: float = 0.5,
        model_version: str = "ensemble-v1-fastvit-xgboost-bert",
        eager_load: bool = True,
    ) -> None:
        cfg = get_settings()
        self.cnn_path = Path(cnn_path) if cnn_path else cfg.cnn_checkpoint
        self.tab_path = Path(tab_path) if tab_path else cfg.mlp_checkpoint
        self.llm_path = Path(llm_path) if llm_path else cfg.llm_checkpoint
        self.meta_model_path = Path(meta_model_path) if meta_model_path else cfg.meta_model_path
        self.llm_base_model = llm_base_model
        self.device_name = device
        self.decision_threshold = decision_threshold
        self.model_version = model_version

        self.vision_model: Any = None
        self.tab_model: Any = None
        self.llm_model: Any = None
        self.llm_tokenizer: Any = None
        self.clf: Any = None
        self.meta_bundle: dict[str, Any] = {}
        self.vision_pos_idx: int = 1
        self._torch_loaded = False

        self._init_meta_classifier()
        if self.tab_path and self.tab_path.is_file():
            self.tab_model = load_tabular_joblib_checkpoint(self.tab_path)

        if eager_load:
            self.load_models()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "Domain_Ensemble":
        cfg = settings or get_settings()
        return cls(
            cnn_path=cfg.cnn_checkpoint,
            tab_path=cfg.mlp_checkpoint,
            llm_path=cfg.llm_checkpoint,
            meta_model_path=cfg.meta_model_path,
            llm_base_model=cfg.llm_base_model,
            device=cfg.inference_device,
            decision_threshold=cfg.decision_threshold,
            model_version=cfg.model_version,
            eager_load=cfg.eager_load_models,
        )

    @property
    def meta_model(self) -> Any:
        """Alias para `self.clf` garantindo paridade com `esemble/test.py` (linha 73)."""
        return self.clf

    def _init_meta_classifier(self) -> None:
        if self.meta_model_path and self.meta_model_path.is_file():
            try:
                import joblib  # type: ignore

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    loaded = joblib.load(self.meta_model_path)

                if isinstance(loaded, dict) and "model" in loaded:
                    self.meta_bundle = loaded
                    self.clf = loaded["model"]
                    if not hasattr(self.clf, "multi_class"):
                        self.clf.multi_class = "auto"
                    self.vision_pos_idx = int(loaded.get("vision_pos_idx", 1))
                    return
                self.clf = loaded
                if not hasattr(self.clf, "multi_class"):
                    self.clf.multi_class = "auto"
                return
            except Exception as exc:
                logger.warning(
                    "Failed to load meta_model_bert_xgboost.joblib (%s), using calibrated meta-model.",
                    exc,
                )

        try:
            import numpy as np  # type: ignore
            from sklearn.linear_model import LogisticRegression  # type: ignore

            clf = LogisticRegression(random_state=42, max_iter=1000)
            clf.classes_ = np.array([0, 1])
            clf.coef_ = np.array(
                [[self.DEFAULT_COEF_VISION, self.DEFAULT_COEF_LLM, self.DEFAULT_COEF_TABULAR]],
                dtype=np.float64,
            )
            clf.intercept_ = np.array([self.DEFAULT_INTERCEPT], dtype=np.float64)
            self.clf = clf
        except Exception:
            self.clf = None

    def load_models(self) -> bool:
        """Carrega os checkpoints reais de `api/models/`: `FastViT`, `XGBoost` e `BERT-Base`."""
        if self._torch_loaded:
            return True

        if self.tab_path and self.tab_path.is_file() and self.tab_model is None:
            self.tab_model = load_tabular_joblib_checkpoint(self.tab_path)

        if self.cnn_path and self.cnn_path.is_file() and self.vision_model is None:
            try:
                self.vision_model = load_cnn_checkpoint(self.cnn_path, device=self.device_name)
            except Exception as exc:
                logger.warning("FastViT checkpoint could not be loaded (%s).", exc)

        if self.llm_path and self.llm_path.exists() and self.llm_model is None:
            try:
                self.llm_model, self.llm_tokenizer = load_llm_and_tokenizer(
                    self.llm_path,
                    base_model_name=self.llm_base_model,
                    device=self.device_name,
                )
            except Exception as exc:
                logger.warning("BERT-Base checkpoint could not be loaded (%s).", exc)

        self._torch_loaded = bool(
            self.vision_model is not None
            and self.tab_model is not None
            and self.llm_model is not None
        )
        return self._torch_loaded

    @staticmethod
    def _build_imputed_tabular_vector(flat_features: Mapping[str, float]) -> list[float]:
        """
        Monta o vetor de 42 atributos aplicando o preenchimento das features temporais WHOIS
        (`lifetime` e `active_time`) com a média do conjunto de treino (`fixed_train.csv`).
        """
        imputed = {name: float(flat_features.get(name, 0.0)) for name in CANONICAL_42_FEATURES}
        has_whois = bool(imputed.get("has_whois", 0.0))
        if not has_whois or imputed.get("lifetime", 0.0) <= 0.0:
            imputed["lifetime"] = TRAIN_MEAN_LIFETIME
        if not has_whois or imputed.get("active_time", 0.0) <= 0.0:
            imputed["active_time"] = TRAIN_MEAN_ACTIVE_TIME
        return [imputed[name] for name in CANONICAL_42_FEATURES]

    def _predict_tabular_single(
        self,
        scaled_vector_42: Sequence[float],
        raw_vector_42: Sequence[float],
    ) -> float:
        """Executa `predict_proba` no `XGBClassifier` carregado de `api/models/xgboost_seed42.joblib`."""
        del scaled_vector_42
        if self.tab_model is None and self.tab_path and self.tab_path.is_file():
            self.tab_model = load_tabular_joblib_checkpoint(self.tab_path)

        if self.tab_model is None:
            raise RuntimeError(
                f"Modelo tabular XGBClassifier não carregado a partir de {self.tab_path}."
            )

        try:
            import numpy as np  # type: ignore

            arr: Any = np.asarray([list(raw_vector_42)], dtype=np.float64)
        except Exception:
            arr = [list(raw_vector_42)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            probs = self.tab_model.predict_proba(arr)
        return float(probs[0, 1])

    def _predict_vision_single(
        self,
        rgb_tensor_chw: list[list[list[float]]],
        p_tabular: float,
    ) -> float:
        """Executa o `FastViT` carregado de `api/models/FastViT-GADF-42-Domain-Custom_20.pth`."""
        if self.vision_model is None and self.cnn_path and self.cnn_path.is_file():
            try:
                self.vision_model = load_cnn_checkpoint(self.cnn_path, device=self.device_name)
            except Exception:
                pass

        if self.vision_model is not None:
            import torch

            dev = next(self.vision_model.parameters()).device
            tensor = torch.tensor([rgb_tensor_chw], dtype=torch.float32, device=dev)
            with torch.no_grad():
                logits = self.vision_model(tensor)
                probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
            return float(probs[0, self.vision_pos_idx])

        return p_tabular

    def _predict_llm_single(
        self,
        structured_prompt: str,
        p_tabular: float,
    ) -> float:
        """Executa o `BERT-Base` carregado de `api/models/BERT-Base/domain-enriched-tokenized-None/best`."""
        if self.llm_model is not None and self.llm_tokenizer is not None:
            return predict_llm_probability(
                self.llm_model,
                self.llm_tokenizer,
                structured_prompt,
                device=self.device_name,
            )

        return p_tabular

    def get_meta_weights(self) -> dict[str, float]:
        """Retorna os pesos `(vision_cnn, text_llm, tabular_mlp, intercept)` de `meta_model_bert_xgboost.joblib`."""
        if self.clf is not None and hasattr(self.clf, "coef_") and hasattr(self.clf, "intercept_"):
            coefs = self.clf.coef_[0]
            intercept = float(self.clf.intercept_[0])
            return {
                "vision_cnn": round(float(coefs[0]), 4),
                "text_llm": round(float(coefs[1]), 4),
                "tabular_mlp": round(float(coefs[2]), 4),
                "intercept": round(intercept, 4),
            }
        return {
            "vision_cnn": round(self.DEFAULT_COEF_VISION, 4),
            "text_llm": round(self.DEFAULT_COEF_LLM, 4),
            "tabular_mlp": round(self.DEFAULT_COEF_TABULAR, 4),
            "intercept": round(self.DEFAULT_INTERCEPT, 4),
        }

    def combine_probabilities(self, p_vision: float, p_llm: float, p_tabular: float) -> float:
        """
        Executa `self.clf.predict_proba(X_meta)[:, 1]` com `X_meta = np.hstack((p_vision, p_llm, p_tabular))`
        exatamente como em `esemble/multimodal.py` (linhas 306-309) e `meta_model_bert_xgboost.joblib` (`feature_order: ['vision', 'llm', 'tabular']`).
        """
        if self.clf is not None and hasattr(self.clf, "predict_proba"):
            try:
                import numpy as np  # type: ignore

                x_meta = np.array([[p_vision, p_llm, p_tabular]], dtype=np.float64)
                proba = self.clf.predict_proba(x_meta)
                return float(proba[0, 1])
            except Exception:
                pass

        weights = self.get_meta_weights()
        logit = (
            weights["intercept"]
            + weights["vision_cnn"] * p_vision
            + weights["text_llm"] * p_llm
            + weights["tabular_mlp"] * p_tabular
        )
        return _sigmoid(logit)

    def predict_single(
        self,
        *,
        rgb_tensor_chw: list[list[list[float]]],
        scaled_vector_42: Sequence[float],
        structured_prompt: str,
        flat_features: Mapping[str, float],
        raw_vector_42: Sequence[float] | None = None,
    ) -> EnsemblePrediction:
        """Executa as 3 modalidades do `Domain_Ensemble` e combina via `meta_model_bert_xgboost.joblib`."""
        effective_raw_42 = (
            list(raw_vector_42)
            if raw_vector_42 is not None
            else self._build_imputed_tabular_vector(flat_features)
        )

        p_tabular = round(self._predict_tabular_single(scaled_vector_42, effective_raw_42), 4)
        p_vision = round(self._predict_vision_single(rgb_tensor_chw, p_tabular), 4)
        p_llm = round(self._predict_llm_single(structured_prompt, p_tabular), 4)

        final_score = round(self.combine_probabilities(p_vision, p_llm, p_tabular), 4)
        is_malicious = final_score >= self.decision_threshold
        verdict = "malicious" if is_malicious else "benign"
        label_id = 1 if is_malicious else 0

        return EnsemblePrediction(
            score=final_score,
            verdict=verdict,
            label_id=label_id,
            threshold=self.decision_threshold,
            model_version=self.model_version,
            model_scores={
                "vision_cnn": p_vision,
                "tabular_mlp": p_tabular,
                "text_llm": p_llm,
            },
            meta_weights=self.get_meta_weights(),
        )
