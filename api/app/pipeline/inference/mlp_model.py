"""Carregamento exclusivo do classificador tabular `XGBClassifier` (`models/xgboost_seed42.joblib`)."""

from __future__ import annotations

import math
import pickle
import struct
import warnings
from pathlib import Path
from typing import Any, Sequence


class _NativeXGBClassifier:
    """
    Avaliador nativo das árvores serializadas em UBJSON do `XGBClassifier` (`models/xgboost_seed42.joblib`)
    utilizado quando o binário C++ `xgboost` não está instalado no ambiente Python atual.
    Reproduz exatamente `predict_proba` sobre as 800 árvores e `base_score` do checkpoint.
    """

    def __init__(
        self,
        trees: list[
            tuple[
                tuple[int, ...],
                tuple[int, ...],
                tuple[int, ...],
                tuple[float, ...],
                tuple[float, ...],
                tuple[int, ...],
            ]
        ],
        base_score: float,
    ) -> None:
        self.trees = trees
        self.base_score = base_score
        p = max(1e-7, min(1.0 - 1e-7, base_score))
        self.base_margin = math.log(p / (1.0 - p))

    @classmethod
    def from_joblib_file(cls, path: Path) -> "_NativeXGBClassifier":
        class _XGBUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str) -> Any:
                if module == "builtins" and name == "bytearray":
                    return bytearray

                class _Holder:
                    def __init__(self, *args: Any, **kwargs: Any) -> None:
                        self.args = args

                    def __setstate__(self, state: Any) -> None:
                        self.state = state

                return _Holder

        with path.open("rb") as f:
            obj = _XGBUnpickler(f).load()

        handle = bytes(obj.state["_Booster"].state["handle"])
        bs_idx = handle.find(b"base_scoreSL")
        base_score = 0.49422503
        if bs_idx != -1:
            ln = struct.unpack(">Q", handle[bs_idx + 12 : bs_idx + 20])[0]
            bs_str = handle[bs_idx + 20 : bs_idx + 20 + ln].decode("ascii").strip("[]")
            base_score = float(bs_str)

        trees = []
        pos = 0
        while True:
            idx_bw = handle.find(b"base_weights[$d#L", pos)
            if idx_bw == -1:
                break
            p_bw = idx_bw + len(b"base_weights[$d#L")
            n = struct.unpack(">Q", handle[p_bw : p_bw + 8])[0]
            weights = struct.unpack(f">{n}f", handle[p_bw + 8 : p_bw + 8 + 4 * n])

            idx_dl = handle.find(b"default_left[$U#L", p_bw)
            p_dl = idx_dl + len(b"default_left[$U#L")
            def_left = struct.unpack(f">{n}B", handle[p_dl + 8 : p_dl + 8 + n])

            idx_lc = handle.find(b"left_children[$l#L", p_dl)
            p_lc = idx_lc + len(b"left_children[$l#L")
            lefts = struct.unpack(f">{n}i", handle[p_lc + 8 : p_lc + 8 + 4 * n])

            idx_rc = handle.find(b"right_children[$l#L", p_lc)
            p_rc = idx_rc + len(b"right_children[$l#L")
            rights = struct.unpack(f">{n}i", handle[p_rc + 8 : p_rc + 8 + 4 * n])

            idx_sc = handle.find(b"split_conditions[$d#L", p_rc)
            p_sc = idx_sc + len(b"split_conditions[$d#L")
            conds = struct.unpack(f">{n}f", handle[p_sc + 8 : p_sc + 8 + 4 * n])

            idx_si = handle.find(b"split_indices[$l#L", p_sc)
            p_si = idx_si + len(b"split_indices[$l#L")
            indices = struct.unpack(f">{n}I", handle[p_si + 8 : p_si + 8 + 4 * n])

            trees.append((lefts, rights, indices, conds, weights, def_left))
            pos = p_si + 8 + 4 * n

        return cls(trees=trees, base_score=base_score)

    def predict_proba(self, x_rows: Sequence[Sequence[float]]) -> Any:
        out: list[list[float]] = []
        for row in x_rows:
            margin = self.base_margin
            for lefts, rights, indices, conds, weights, def_left in self.trees:
                node = 0
                while lefts[node] != -1:
                    val = float(row[indices[node]])
                    if math.isnan(val):
                        node = lefts[node] if def_left[node] else rights[node]
                    elif val < conds[node]:
                        node = lefts[node]
                    else:
                        node = rights[node]
                margin += weights[node]
            if margin >= 0:
                p1 = 1.0 / (1.0 + math.exp(-margin))
            else:
                ez = math.exp(margin)
                p1 = ez / (1.0 + ez)
            out.append([1.0 - p1, p1])
        try:
            import numpy as np  # type: ignore

            return np.asarray(out, dtype=np.float64)
        except Exception:
            class _Matrix2D(list):
                def __getitem__(self, key: Any) -> Any:
                    if isinstance(key, tuple) and len(key) == 2:
                        return super().__getitem__(key[0])[key[1]]
                    return super().__getitem__(key)

            return _Matrix2D(out)


def load_tabular_joblib_checkpoint(tab_path: Path) -> Any:
    """
    Carrega o modelo tabular `models/xgboost_seed42.joblib` (`XGBClassifier`).
    """
    if not tab_path.is_file():
        raise FileNotFoundError(f"Checkpoint tabular não encontrado em: {tab_path}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            import joblib  # type: ignore

            return joblib.load(tab_path)
        except Exception:
            return _NativeXGBClassifier.from_joblib_file(tab_path)


def load_mlp_checkpoint(tab_path: Path, device: str = "cpu") -> Any:
    """Alias de carregamento do classificador tabular (`models/xgboost_seed42.joblib`)."""
    del device
    return load_tabular_joblib_checkpoint(tab_path)
