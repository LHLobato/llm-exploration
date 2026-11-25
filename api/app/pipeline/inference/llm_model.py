"""Carregamento e inferência do modelo de linguagem `BERT-Base` (`models/BERT-Base/domain-enriched-tokenized-None/best`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.pipeline.constants import LLM_MAX_LENGTH


def load_llm_and_tokenizer(
    llm_path: Path,
    base_model_name: str = "google-bert/bert-base-uncased",
    device: str = "cpu",
) -> tuple[Any, Any]:
    """
    Carrega o `AutoModelForSequenceClassification` e o `AutoTokenizer` diretamente
    do diretório `models/BERT-Base/domain-enriched-tokenized-None/best` (`BertForSequenceClassification`).
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

    del base_model_name
    if not llm_path.exists():
        raise FileNotFoundError(f"Checkpoint do BERT-Base não encontrado em: {llm_path}")

    torch_device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

    llm_model = AutoModelForSequenceClassification.from_pretrained(
        str(llm_path),
        local_files_only=True,
    )
    llm_model.to(torch_device)
    llm_model.eval()

    tokenizer = AutoTokenizer.from_pretrained(str(llm_path), local_files_only=True)
    return llm_model, tokenizer


def predict_llm_probability(
    llm_model: Any,
    tokenizer: Any,
    structured_prompt: str,
    device: str = "cpu",
    max_len: int = LLM_MAX_LENGTH,
) -> float:
    """
    Tokeniza o prompt enriquecido de 7 seções (`data/test-prompt.py`) e retorna `P(Malicious)` (`probs[0, 1]`).
    """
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
        probs = torch.softmax(outputs.logits, dim=-1).detach().cpu().numpy()

    return float(probs[0, 1])
