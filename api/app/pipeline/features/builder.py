"""Montagem do vetor canônico de 42 atributos, preenchimento WHOIS com médias de treino e aplicação do `tabular_scaler.joblib`."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from app.pipeline.constants import (
    CANONICAL_42_FEATURES,
    DNS_COUNTS_AND_FLAGS_KEYS,
    LEXICAL_FEATURE_ORDER,
    SOA_PARAMS_KEYS,
    TRAIN_MEAN_ACTIVE_TIME,
    TRAIN_MEAN_LIFETIME,
    TTL_STATS_KEYS,
    WHOIS_RISK_FEATURE_ORDER,
)

DEFAULT_SCALER_PATH = Path(__file__).resolve().parents[3] / "models" / "tabular_scaler.joblib"

# Limites mínimos e máximos empíricos das 42 colunas extraídos de `models/tabular_scaler.joblib` (`fixed_train.csv`)
_EMPIRICAL_MIN_MAX: dict[str, tuple[float, float]] = {
    "lex_length": (4.0, 133.0),
    "lex_digit_count": (0.0, 60.0),
    "lex_digit_ratio": (0.0, 0.9375),
    "lex_vowel_ratio": (0.0, 1.0),
    "lex_consonant_ratio": (0.0, 1.0),
    "lex_special_char_ratio": (0.01492537, 0.457627119),
    "lex_entropy": (0.45105819, 4.95277236),
    "lex_hyphen_count": (0.0, 26.0),
    "lex_starts_with_digit": (0.0, 1.0),
    "lex_has_repeated_chars": (0.0, 1.0),
    "lex_max_consonant_seq": (0.0, 60.0),
    "lex_max_digit_seq": (0.0, 60.0),
    "lex_unique_char_ratio": (0.0752, 1.0),
    "A Count": (0.0, 39.0),
    "IP Count": (0.0, 116.0),
    "MX Count": (0.0, 26.0),
    "NS Count": (0.0, 20.0),
    "A Missing": (0.0, 1.0),
    "ASN Count": (0.0, 24.0),
    "SOA Retry": (0.0, 2419200.0),
    "AAAA Count": (0.0, 112.0),
    "MX Missing": (0.0, 1.0),
    "A TTL Count": (0.0, 40.0),
    "CNAME Count": (0.0, 1.0),
    "SOA Minimum": (0.0, 2147483650.0),
    "SOA Missing": (0.0, 1.0),
    "SOA Refresh": (0.0, 155520000.0),
    "A Medium TTL": (0.0, 43500.0),
    "MX Medium TTL": (0.0, 86400.0),
    "SOA TTL Count": (0.0, 1.0),
    "SOA Medium TTL": (0.0, 86400.0),
    "AAAA Medium TTL": (0.0, 86400.0),
    "SOA Expire Length": (0.0, 10.0),
    "SOA Serial Length": (0.0, 10.0),
    "A TTL Standard Deviation": (0.0, 60669.7618),
    "SOA TTL Standard Deviation": (0.0, 86400.0),
    "has_whois": (0.0, 1.0),
    "lifetime": (0.99726027, 127.084932),
    "active_time": (-10.22465753, 55.890411),
    "has_country": (0.0, 1.0),
    "CCR": (0.0, 1.0),
    "CCA": (0.0, 1.0),
}


@dataclass(frozen=True)
class AssembledFeatures:
    """
    Agrupa:
    - `flat_features`: dicionário plano com os 42 atributos brutos (para composição de prompts sem aplicar scaler nem preenchimento WHOIS);
    - `raw_vector_42`: vetor ordenado de 42 atributos com preenchimento das médias de treino (`lifetime` e `active_time`) quando `has_whois == 0`;
    - `scaled_vector_42`: vetor de 42 atributos após aplicação do `tabular_scaler.joblib` (para geração da imagem GADF e entrada no modelo tabular);
    - `grouped_features`: JSON agrupado para retorno na resposta da API.
    """

    flat_features: dict[str, float]
    raw_vector_42: list[float]
    scaled_vector_42: list[float]
    grouped_features: dict[str, dict[str, float | int]]


class FeatureVectorBuilder:
    """
    Constrói o vetor canônico de 42 atributos na ordem exata de `CANONICAL_42_FEATURES`,
    aplica o preenchimento de `lifetime` e `active_time` com as médias de `fixed_train.csv`
    (sem alterar os dados brutos usados na composição do prompt) e aplica o `MinMaxScaler`
    carregado de `models/tabular_scaler.joblib`.
    """

    def __init__(self, scaler_path: Path | None = None) -> None:
        self._scaler: Any = None
        candidates = [
            scaler_path,
            DEFAULT_SCALER_PATH,
            DEFAULT_SCALER_PATH.parent / "hf_hub" / "scaler" / "tabular_scaler.joblib",
        ]
        resolved_path = next((p for p in candidates if p is not None and p.is_file()), None)
        if resolved_path and resolved_path.is_file():
            try:
                import joblib  # type: ignore

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    loaded = joblib.load(resolved_path)
                if isinstance(loaded, dict) and "scaler" in loaded:
                    self._scaler = loaded["scaler"]
                else:
                    self._scaler = loaded
            except Exception:
                self._scaler = None

    def scale_vector(self, raw_vector_42: list[float]) -> list[float]:
        """Aplica o `MinMaxScaler` (`tabular_scaler.joblib`) ao vetor de 42 atributos."""
        if len(raw_vector_42) != 42:
            raise ValueError(f"Esperados 42 atributos, recebidos {len(raw_vector_42)}.")

        if self._scaler is not None:
            try:
                import numpy as np  # type: ignore

                arr = np.asarray([raw_vector_42], dtype=np.float64)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    transformed = self._scaler.transform(arr)[0]
                return [float(max(0.0, min(1.0, v))) for v in transformed]
            except Exception:
                pass

        scaled: list[float] = []
        for idx, name in enumerate(CANONICAL_42_FEATURES):
            val = float(raw_vector_42[idx])
            lo, hi = _EMPIRICAL_MIN_MAX.get(name, (0.0, 1.0))
            if hi <= lo:
                scaled.append(0.0)
            else:
                norm = (val - lo) / (hi - lo)
                scaled.append(float(max(0.0, min(1.0, norm))))
        return scaled

    def assemble(
        self,
        lexical: Mapping[str, float],
        dns_features: Mapping[str, float],
        whois_risk: Mapping[str, float],
    ) -> AssembledFeatures:
        """
        Combina os 3 grupos de atributos garantindo:
        1. `flat_features` preserva os valores brutos (sem scaler e sem preenchimento artificial de `lifetime`/`active_time` quando `has_whois == 0`) para a composição do prompt de 7 seções;
        2. `raw_vector_42` preenche `lifetime = TRAIN_MEAN_LIFETIME` (`13.367311477661133`) e `active_time = TRAIN_MEAN_ACTIVE_TIME` (`12.336384773254395`) quando o WHOIS/datas temporais estão ausentes;
        3. `scaled_vector_42` aplica o `tabular_scaler.joblib` sobre `raw_vector_42` para a geração da imagem GADF 42×42 e inferência tabular.
        """
        combined_raw: dict[str, float] = {}
        for key in LEXICAL_FEATURE_ORDER:
            combined_raw[key] = float(lexical.get(key, 0.0))
        for key in CANONICAL_42_FEATURES[13:36]:
            combined_raw[key] = float(dns_features.get(key, 0.0))
        for key in WHOIS_RISK_FEATURE_ORDER:
            combined_raw[key] = float(whois_risk.get(key, 0.0))

        # Cópia com preenchimento das features temporais WHOIS usando a média do conjunto de treino (fixed_train.csv)
        # apenas para o scaler / imagem / modelo tabular (não afeta combined_raw usado no prompt)
        tabular_imputed = dict(combined_raw)
        has_whois = bool(float(tabular_imputed.get("has_whois", 0.0)))
        if not has_whois or tabular_imputed.get("lifetime", 0.0) <= 0.0:
            tabular_imputed["lifetime"] = TRAIN_MEAN_LIFETIME
        if not has_whois or tabular_imputed.get("active_time", 0.0) <= 0.0:
            tabular_imputed["active_time"] = TRAIN_MEAN_ACTIVE_TIME

        raw_vector_42 = [tabular_imputed[name] for name in CANONICAL_42_FEATURES]
        scaled_vector_42 = self.scale_vector(raw_vector_42)

        grouped = {
            "lexical": {
                k: (
                    int(combined_raw[k])
                    if k
                    in {
                        "lex_length",
                        "lex_digit_count",
                        "lex_hyphen_count",
                        "lex_starts_with_digit",
                        "lex_has_repeated_chars",
                        "lex_max_consonant_seq",
                        "lex_max_digit_seq",
                    }
                    else round(combined_raw[k], 4)
                )
                for k in LEXICAL_FEATURE_ORDER
            },
            "dns_counts_and_flags": {
                k: int(round(combined_raw[k])) for k in DNS_COUNTS_AND_FLAGS_KEYS
            },
            "ttl_stats": {
                k: (
                    int(round(combined_raw[k]))
                    if k in {"A TTL Count", "SOA TTL Count"}
                    else round(combined_raw[k], 2)
                )
                for k in TTL_STATS_KEYS
            },
            "soa_params": {k: int(round(combined_raw[k])) for k in SOA_PARAMS_KEYS},
            "whois_and_risk": {
                k: round(tabular_imputed[k], 4) for k in WHOIS_RISK_FEATURE_ORDER
            },
        }

        return AssembledFeatures(
            flat_features=combined_raw,
            raw_vector_42=raw_vector_42,
            scaled_vector_42=scaled_vector_42,
            grouped_features=grouped,
        )
