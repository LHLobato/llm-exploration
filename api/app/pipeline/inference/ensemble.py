"""Implementação do `Domain_Ensemble` com suporte nativo a ONNX Runtime (`FastViT` e `BERT-Base`), `XGBoost`, `meta_model_bert_xgboost.joblib` e download automático de repositório privado do Hugging Face Hub."""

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
from app.pipeline.inference.cnn_model import (
    FASTVIT_ONNX_FILENAME,
    load_cnn_checkpoint,
    predict_cnn_probability,
    resolve_fastvit_onnx_path,
)
from app.pipeline.inference.llm_model import (
    BERT_ONNX_FILENAME,
    load_llm_and_tokenizer,
    predict_llm_probability,
    resolve_bert_onnx_file_and_dir,
)
from app.pipeline.inference.mlp_model import load_tabular_joblib_checkpoint

logger = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def sync_models_from_hf_hub(
    repo_id: str | None,
    hf_token: str | None,
    models_root: Path,
) -> dict[str, Path]:
    """
    Baixa sob demanda os artefatos do repositório privado no Hugging Face Hub (`repo_id`),
    como criado pelo script `api/models/upload_models.py`:
      - `bert/` (`model.onnx`, `config.json`, `tokenizer.json`, `tokenizer_config.json`)
      - `fastvit/fastvit_gadf_42.onnx`
      - `xgboost/xgboost_seed42.joblib`
      - `meta/meta_model_bert_xgboost.joblib`
      - `scaler/tabular_scaler.joblib`
    Retorna os caminhos locais sincronizados.
    """
    if not repo_id or repo_id.startswith("seu-usuario/"):
        return {}

    try:
        from huggingface_hub import hf_hub_download, snapshot_download  # type: ignore
    except ImportError as exc:
        logger.warning("huggingface_hub não instalado para baixar '%s': %s", repo_id, exc)
        return {}

    resolved: dict[str, Path] = {}
    models_root.mkdir(parents=True, exist_ok=True)

    # 1. Baixa snapshot ou arquivos individuais para cache local em `models_root/hf_hub`
    hub_dir = models_root / "hf_hub"
    try:
        snapshot_path = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="model",
                token=hf_token,
                local_dir=str(hub_dir),
            )
        )
        bert_dir = snapshot_path / "bert"
        if (bert_dir / BERT_ONNX_FILENAME).is_file():
            resolved["llm_path"] = bert_dir

        fastvit_onnx = snapshot_path / "fastvit" / FASTVIT_ONNX_FILENAME
        if fastvit_onnx.is_file():
            resolved["cnn_path"] = fastvit_onnx
        else:
            onnx_candidates = sorted((snapshot_path / "fastvit").glob("*.onnx")) if (snapshot_path / "fastvit").is_dir() else []
            if onnx_candidates:
                resolved["cnn_path"] = onnx_candidates[0]

        xgb_file = snapshot_path / "xgboost" / "xgboost_seed42.joblib"
        if xgb_file.is_file():
            resolved["tab_path"] = xgb_file

        meta_file = snapshot_path / "meta" / "meta_model_bert_xgboost.joblib"
        if meta_file.is_file():
            resolved["meta_model_path"] = meta_file

        scaler_file = snapshot_path / "scaler" / "tabular_scaler.joblib"
        if scaler_file.is_file():
            resolved["tabular_scaler_path"] = scaler_file

        return resolved
    except Exception as exc:
        logger.warning(
            "Falha ao sincronizar snapshot do Hugging Face Hub '%s' (%s). Tentando download individual...",
            repo_id,
            exc,
        )

    # Fallback arquivo por arquivo via hf_hub_download
    file_map = {
        "cnn_path": f"fastvit/{FASTVIT_ONNX_FILENAME}",
        "tab_path": "xgboost/xgboost_seed42.joblib",
        "meta_model_path": "meta/meta_model_bert_xgboost.joblib",
        "tabular_scaler_path": "scaler/tabular_scaler.joblib",
    }
    for key, remote_path in file_map.items():
        try:
            downloaded = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=remote_path,
                    repo_type="model",
                    token=hf_token,
                    local_dir=str(hub_dir),
                )
            )
            if downloaded.is_file():
                resolved[key] = downloaded
        except Exception:
            pass

    for bert_remote in ("bert/model.onnx", "bert/config.json", "bert/tokenizer.json", "bert/tokenizer_config.json"):
        try:
            downloaded = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=bert_remote,
                    repo_type="model",
                    token=hf_token,
                    local_dir=str(hub_dir),
                )
            )
            if downloaded.name == BERT_ONNX_FILENAME and downloaded.is_file():
                resolved["llm_path"] = downloaded.parent
        except Exception:
            pass

    return resolved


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
    ou de um repositório privado do Hugging Face Hub (`HF_MODEL_REPO_ID` + `HF_TOKEN`):
    1. `vision_model`: `FastViT` otimizado para ONNX Runtime (`fastvit_gadf_42.onnx`, ou fallback `.pth`, imagem GADF 42×42 RGB gerada após o scaler).
    2. `llm_model`: `BERT-Base` otimizado para ONNX Runtime (`bert/model.onnx`, ou fallback PyTorch `best/`, prompt de 7 seções sem scaler).
    3. `tab_model`: `XGBClassifier` (`xgboost_seed42.joblib`, 42 atributos com `lifetime`/`active_time` preenchidos pela média de `fixed_train.csv`).
    4. `clf` / `meta_model`: `LogisticRegression` carregado de `meta_model_bert_xgboost.joblib` combinando `X_meta = np.hstack((p_vision, p_llm, p_tabular))`.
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
        hf_model_repo_id: str | None = None,
        hf_token: str | None = None,
        models_root: Path | str | None = None,
    ) -> None:
        cfg = get_settings()
        self.models_root = Path(models_root) if models_root else cfg.models_root
        self.cnn_path = Path(cnn_path) if cnn_path else cfg.cnn_checkpoint
        self.tab_path = Path(tab_path) if tab_path else cfg.mlp_checkpoint
        self.llm_path = Path(llm_path) if llm_path else cfg.llm_checkpoint
        self.meta_model_path = Path(meta_model_path) if meta_model_path else cfg.meta_model_path
        self.llm_base_model = llm_base_model
        self.device_name = device
        self.decision_threshold = decision_threshold
        self.model_version = model_version
        self.hf_model_repo_id = (
            hf_model_repo_id if hf_model_repo_id is not None else getattr(cfg, "hf_model_repo_id", None)
        )
        self.hf_token = hf_token if hf_token is not None else cfg.hf_token

        self.vision_model: Any = None
        self.tab_model: Any = None
        self.llm_model: Any = None
        self.llm_tokenizer: Any = None
        self.clf: Any = None
        self.meta_bundle: dict[str, Any] = {}
        self.vision_pos_idx: int = 1
        self._torch_loaded = False
        self._hf_synced = False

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
            hf_model_repo_id=getattr(cfg, "hf_model_repo_id", None),
            hf_token=cfg.hf_token,
            models_root=cfg.models_root,
        )

    @property
    def meta_model(self) -> Any:
        """Alias para `self.clf` garantindo paridade com `esemble/test.py` (linha 73)."""
        return self.clf

    def _has_local_vision_artifact(self) -> bool:
        if not self.cnn_path:
            return False
        return self.cnn_path.is_file() or resolve_fastvit_onnx_path(self.cnn_path) is not None

    def _has_local_llm_artifact(self) -> bool:
        if not self.llm_path:
            return False
        onnx_file, _ = resolve_bert_onnx_file_and_dir(self.llm_path)
        return onnx_file is not None or self.llm_path.exists()

    def _ensure_hf_artifacts_if_needed(self) -> None:
        """
        Se `hf_model_repo_id` estiver configurado e algum artefato local (`.onnx` ou `.joblib`)
        não estiver presente no container (ex.: deploy no Hugging Face Spaces sem modelos na imagem),
        baixa os artefatos do repositório privado no Hugging Face Hub.
        """
        if self._hf_synced or not self.hf_model_repo_id:
            return

        needs_sync = (
            not (self.tab_path and self.tab_path.is_file())
            or not (self.meta_model_path and self.meta_model_path.is_file())
            or resolve_fastvit_onnx_path(self.cnn_path) is None
            or resolve_bert_onnx_file_and_dir(self.llm_path)[0] is None
        )
        if not needs_sync:
            return

        self._hf_synced = True
        downloaded = sync_models_from_hf_hub(
            repo_id=self.hf_model_repo_id,
            hf_token=self.hf_token,
            models_root=self.models_root,
        )
        if not downloaded:
            return

        if "cnn_path" in downloaded and resolve_fastvit_onnx_path(self.cnn_path) is None:
            self.cnn_path = downloaded["cnn_path"]
        if "llm_path" in downloaded and resolve_bert_onnx_file_and_dir(self.llm_path)[0] is None:
            self.llm_path = downloaded["llm_path"]
        if "tab_path" in downloaded and not (self.tab_path and self.tab_path.is_file()):
            self.tab_path = downloaded["tab_path"]
        if "meta_model_path" in downloaded and not (self.meta_model_path and self.meta_model_path.is_file()):
            self.meta_model_path = downloaded["meta_model_path"]
            self._init_meta_classifier()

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
        """
        Carrega os modelos do `Domain_Ensemble` (`FastViT`, `XGBoost` e `BERT-Base`),
        priorizando as sessões otimizadas do ONNX Runtime (locais ou baixadas do Hugging Face Hub).
        """
        if self._torch_loaded:
            return True

        self._ensure_hf_artifacts_if_needed()

        if self.tab_path and self.tab_path.is_file() and self.tab_model is None:
            self.tab_model = load_tabular_joblib_checkpoint(self.tab_path)

        if self._has_local_vision_artifact() and self.vision_model is None:
            try:
                self.vision_model = load_cnn_checkpoint(self.cnn_path, device=self.device_name)
            except Exception as exc:
                logger.warning("FastViT checkpoint could not be loaded (%s).", exc)

        if self._has_local_llm_artifact() and self.llm_model is None:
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
        if self.tab_model is None:
            self._ensure_hf_artifacts_if_needed()
            if self.tab_path and self.tab_path.is_file():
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
        """Executa o `FastViT` (ONNX Runtime ou PyTorch)."""
        if self.vision_model is None and self._has_local_vision_artifact():
            try:
                self.vision_model = load_cnn_checkpoint(self.cnn_path, device=self.device_name)
            except Exception:
                pass

        if self.vision_model is not None:
            return predict_cnn_probability(
                self.vision_model,
                rgb_tensor_chw,
                pos_idx=self.vision_pos_idx,
            )

        return p_tabular

    def _predict_llm_single(
        self,
        structured_prompt: str,
        p_tabular: float,
    ) -> float:
        """Executa o `BERT-Base` (ONNX Runtime ou PyTorch)."""
        if self.llm_model is None and self._has_local_llm_artifact():
            try:
                self.llm_model, self.llm_tokenizer = load_llm_and_tokenizer(
                    self.llm_path,
                    base_model_name=self.llm_base_model,
                    device=self.device_name,
                )
            except Exception:
                pass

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
