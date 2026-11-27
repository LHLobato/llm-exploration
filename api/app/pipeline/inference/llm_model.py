"""Carregamento e inferência do modelo de linguagem `BERT-Base` otimizado para ONNX Runtime (com fallback para PyTorch)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

from app.pipeline.constants import LLM_MAX_LENGTH

BERT_ONNX_FILENAME: str = "model.onnx"


def _resolve_ort_providers(device: str = "cpu") -> list[str]:
    """Seleciona os ExecutionProviders do ONNX Runtime priorizando CUDA quando solicitado e disponível."""
    try:
        import onnxruntime as ort  # type: ignore

        available = set(ort.get_available_providers())
        if device.startswith("cuda") and "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    except Exception:
        pass
    return ["CPUExecutionProvider"]


def _softmax_2d(logits_row: Sequence[float]) -> list[float]:
    max_val = max(float(v) for v in logits_row)
    exps = [math.exp(float(v) - max_val) for v in logits_row]
    total = sum(exps) or 1.0
    return [v / total for v in exps]


def resolve_bert_onnx_file_and_dir(llm_path: Path) -> tuple[Path | None, Path]:
    """
    Resolve `(onnx_file, tokenizer_dir)` a partir de `llm_path`:
    - Se `llm_path` for um arquivo `.onnx`, retorna `(llm_path, llm_path.parent)`.
    - Se `llm_path` for um diretório contendo `model.onnx` (ou qualquer `*.onnx`), usa esse diretório.
    - Se `llm_path` apontar para o diretório PyTorch legado (`models/BERT-Base/.../best`),
      verifica automaticamente se a versão exportada para ONNX existe em `models/onnx/bert/model.onnx`.
    """
    if llm_path.is_file() and llm_path.suffix.lower() == ".onnx":
        return llm_path, llm_path.parent

    if llm_path.is_dir():
        direct_onnx = llm_path / BERT_ONNX_FILENAME
        if direct_onnx.is_file():
            return direct_onnx, llm_path
        any_onnx = sorted(llm_path.glob("*.onnx"))
        if any_onnx:
            return any_onnx[0], llm_path

    # Procura no diretório `models/onnx/bert` ou `models/bert` adjacente
    for parent in (llm_path.parent, *llm_path.parents):
        if parent.name == "models" or (parent / "onnx" / "bert" / BERT_ONNX_FILENAME).is_file():
            for candidate_dir in (parent / "onnx" / "bert", parent / "bert"):
                candidate_onnx = candidate_dir / BERT_ONNX_FILENAME
                if candidate_onnx.is_file():
                    tok_dir = candidate_dir if (candidate_dir / "tokenizer.json").is_file() else llm_path
                    return candidate_onnx, tok_dir
            break

    return None, llm_path


def load_bert_onnx_session(onnx_path: Path, device: str = "cpu") -> Any:
    """Inicializa uma `onnxruntime.InferenceSession` para o modelo `BERT-Base`."""
    import onnxruntime as ort  # type: ignore

    if not onnx_path.is_file():
        raise FileNotFoundError(f"Modelo ONNX do BERT-Base não encontrado em: {onnx_path}")

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = _resolve_ort_providers(device)
    return ort.InferenceSession(str(onnx_path), sess_options=sess_options, providers=providers)


def is_onnx_llm_session(llm_model: Any) -> bool:
    """Retorna `True` se `llm_model` for uma sessão do ONNX Runtime (`InferenceSession`)."""
    return hasattr(llm_model, "run") and hasattr(llm_model, "get_inputs")


def _load_tokenizer(tokenizer_dir: Path, fallback_dir: Path | None = None) -> Any:
    """
    Carrega o `AutoTokenizer` de `tokenizer_dir` (ou `fallback_dir`),
    com suporte a fallback para `tokenizers.Tokenizer` puro caso `transformers` não esteja instalado.
    """
    try:
        from transformers import AutoTokenizer  # type: ignore

        try:
            return AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
        except Exception:
            if fallback_dir is not None and fallback_dir.exists():
                return AutoTokenizer.from_pretrained(str(fallback_dir), local_files_only=True)
            raise
    except ImportError:
        from tokenizers import Tokenizer  # type: ignore

        tok_file = tokenizer_dir / "tokenizer.json"
        if not tok_file.is_file() and fallback_dir is not None:
            tok_file = fallback_dir / "tokenizer.json"
        if not tok_file.is_file():
            raise FileNotFoundError(f"Arquivo tokenizer.json não encontrado em: {tokenizer_dir}")
        return Tokenizer.from_file(str(tok_file))


def load_llm_and_tokenizer(
    llm_path: Path,
    base_model_name: str = "google-bert/bert-base-uncased",
    device: str = "cpu",
) -> tuple[Any, Any]:
    """
    Carrega o `BERT-Base` e o respectivo tokenizer priorizando a versão otimizada
    para ONNX Runtime (`model.onnx`). Caso o arquivo `.onnx` não esteja presente,
    faz fallback para `AutoModelForSequenceClassification` (PyTorch).
    """
    del base_model_name
    onnx_file, tok_dir = resolve_bert_onnx_file_and_dir(llm_path)

    if onnx_file is not None and onnx_file.is_file():
        try:
            ort_session = load_bert_onnx_session(onnx_file, device=device)
            tokenizer = _load_tokenizer(tok_dir, fallback_dir=llm_path if llm_path.exists() else None)
            return ort_session, tokenizer
        except Exception:
            if llm_path.is_file() and llm_path.suffix.lower() == ".onnx":
                raise

    if not llm_path.exists():
        raise FileNotFoundError(f"Checkpoint do BERT-Base (.onnx ou PyTorch) não encontrado em: {llm_path}")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

    torch_device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

    llm_model = AutoModelForSequenceClassification.from_pretrained(
        str(llm_path),
        local_files_only=True,
    )
    llm_model.to(torch_device)
    llm_model.eval()

    tokenizer = AutoTokenizer.from_pretrained(str(llm_path), local_files_only=True)
    return llm_model, tokenizer


def _to_int64_array(val: Any) -> Any:
    try:
        import numpy as np  # type: ignore

        return np.asarray(val, dtype=np.int64)
    except Exception:
        return val


def _zeros_like_int64(val: Any) -> Any:
    try:
        import numpy as np  # type: ignore

        return np.zeros_like(val, dtype=np.int64)
    except Exception:
        if isinstance(val, list) and val and isinstance(val[0], list):
            return [[0 for _ in row] for row in val]
        return [[0]]


def _prepare_onnx_inputs(
    ort_session: Any,
    tokenizer: Any,
    structured_prompt: str,
    max_len: int,
) -> dict[str, Any]:
    """Tokeniza `structured_prompt` produzindo tensores NumPy `int64` compatíveis com a sessão ONNX do BERT."""
    expected_inputs = {inp.name for inp in ort_session.get_inputs()}

    if callable(tokenizer):
        encoding = tokenizer(
            structured_prompt,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="np",
        )
        input_ids = _to_int64_array(encoding["input_ids"])
        attention_mask = _to_int64_array(encoding["attention_mask"])
        token_type_ids = (
            _to_int64_array(encoding["token_type_ids"])
            if "token_type_ids" in encoding
            else _zeros_like_int64(input_ids)
        )
    elif hasattr(tokenizer, "encode"):
        # Suporte a `tokenizers.Tokenizer` standalone (sem `transformers`)
        tokenizer.enable_truncation(max_length=max_len)
        tokenizer.enable_padding(length=max_len, pad_id=0, pad_token="[PAD]")
        encoded = tokenizer.encode(structured_prompt)
        input_ids = _to_int64_array([encoded.ids])
        attention_mask = _to_int64_array([encoded.attention_mask])
        token_type_ids = (
            _to_int64_array([encoded.type_ids])
            if getattr(encoded, "type_ids", None)
            else _zeros_like_int64(input_ids)
        )
    else:
        raise TypeError(f"Tokenizer incompatível para inferência ONNX: {type(tokenizer)}")

    candidate_feed = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
    }
    feed = {k: v for k, v in candidate_feed.items() if k in expected_inputs}
    if not feed:
        first_input = ort_session.get_inputs()[0].name
        feed = {first_input: input_ids}
    return feed


def predict_llm_probability(
    llm_model: Any,
    tokenizer: Any,
    structured_prompt: str,
    device: str = "cpu",
    max_len: int = LLM_MAX_LENGTH,
) -> float:
    """
    Tokeniza o prompt enriquecido de 7 seções (`data/test-prompt.py`) e retorna `P(Malicious)` (`probs[0, 1]`),
    executando via ONNX Runtime (`InferenceSession`) ou PyTorch (`AutoModelForSequenceClassification`).
    """
    if is_onnx_llm_session(llm_model):
        ort_inputs = _prepare_onnx_inputs(llm_model, tokenizer, structured_prompt, max_len=max_len)
        outputs = llm_model.run(None, ort_inputs)
        logits = outputs[0][0]
        probs = _softmax_2d(logits)
        return float(probs[1])

    import torch

    torch_device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    encoding = tokenizer(
        structured_prompt,
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )
    inputs = {k: v.to(torch_device) for k, v in encoding.items()}

    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=torch_device.type == "cuda"):
            outputs = llm_model(**inputs)
        probs_np = torch.softmax(outputs.logits, dim=-1).detach().cpu().numpy()

    return float(probs_np[0, 1])
