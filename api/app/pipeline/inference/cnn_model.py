"""Arquitetura, carregamento e inferência do modelo visual `FastViT` via ONNX Runtime (com fallback para PyTorch)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

VISION_NUM_CLASSES: int = 2
FASTVIT_TIMM_MODEL_NAME: str = "fastvit_t8"
FASTVIT_ONNX_FILENAME: str = "fastvit_gadf_42.onnx"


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


def resolve_fastvit_onnx_path(cnn_path: Path) -> Path | None:
    """
    Localiza o arquivo `.onnx` do FastViT a partir de `cnn_path`:
    - Se `cnn_path` já for um arquivo `.onnx` existente, retorna-o;
    - Se `cnn_path` for um diretório contendo `.onnx`, retorna o arquivo ONNX interno;
    - Se `cnn_path` apontar para o `.pth` legado, verifica automaticamente se a versão otimizada
      existe em `models/onnx/fastvit/fastvit_gadf_42.onnx` ou `cnn_path.with_suffix('.onnx')`.
    """
    if cnn_path.is_file() and cnn_path.suffix.lower() == ".onnx":
        return cnn_path

    if cnn_path.is_dir():
        candidate = cnn_path / FASTVIT_ONNX_FILENAME
        if candidate.is_file():
            return candidate
        onnx_files = sorted(cnn_path.glob("*.onnx"))
        if onnx_files:
            return onnx_files[0]

    candidates = [
        cnn_path.with_suffix(".onnx"),
        cnn_path.parent / "onnx" / "fastvit" / FASTVIT_ONNX_FILENAME,
        cnn_path.parent / "fastvit" / FASTVIT_ONNX_FILENAME,
        cnn_path.parent / FASTVIT_ONNX_FILENAME,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_cnn_onnx_session(onnx_path: Path, device: str = "cpu") -> Any:
    """Carrega uma `onnxruntime.InferenceSession` otimizada para o FastViT."""
    import onnxruntime as ort  # type: ignore

    if not onnx_path.is_file():
        raise FileNotFoundError(f"Modelo ONNX do FastViT não encontrado em: {onnx_path}")

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = _resolve_ort_providers(device)
    return ort.InferenceSession(str(onnx_path), sess_options=sess_options, providers=providers)


def build_fastvit_domain_model(num_classes: int = VISION_NUM_CLASSES) -> Any:
    """
    Constrói a arquitetura `FastViT` (`fastvit_t8`, 4 estágios `[48, 96, 192, 384]` e cabeça `head.fc` `(2, 768)`)
    compatível com o checkpoint `models/FastViT-GADF-42-Domain-Custom_20.pth`.
    """
    import timm  # type: ignore

    return timm.create_model(
        FASTVIT_TIMM_MODEL_NAME,
        pretrained=False,
        num_classes=num_classes,
    )


def load_cnn_checkpoint(cnn_path: Path, device: str = "cpu") -> Any:
    """
    Carrega o modelo visual `FastViT` priorizando a versão otimizada para ONNX Runtime
    (`fastvit_gadf_42.onnx`). Caso apenas o checkpoint `.pth` esteja disponível e `onnxruntime`
    não tenha o `.onnx`, realiza fallback para PyTorch.
    """
    onnx_candidate = resolve_fastvit_onnx_path(cnn_path)
    if onnx_candidate is not None:
        try:
            return load_cnn_onnx_session(onnx_candidate, device=device)
        except Exception:
            if cnn_path.suffix.lower() == ".onnx":
                raise

    if not cnn_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint do modelo visual FastViT (.onnx ou .pth) não encontrado em: {cnn_path}"
        )

    import torch

    torch_device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = build_fastvit_domain_model(num_classes=VISION_NUM_CLASSES)
    checkpoint = torch.load(str(cnn_path), map_location=torch_device, weights_only=False)
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    model.to(torch_device)
    model.eval()
    return model


def is_onnx_vision_session(vision_model: Any) -> bool:
    """Retorna `True` se `vision_model` for uma sessão do ONNX Runtime (`InferenceSession`)."""
    return hasattr(vision_model, "run") and hasattr(vision_model, "get_inputs")


def predict_cnn_probability(
    vision_model: Any,
    rgb_tensor_chw: list[list[list[float]]],
    pos_idx: int = 1,
) -> float:
    """
    Executa a inferência do `FastViT` sobre o tensor GADF RGB `(3, 42, 42)` tanto em
    `onnxruntime.InferenceSession` quanto em módulo PyTorch (`torch.nn.Module`), retornando `P(Malicious)`.
    """
    if is_onnx_vision_session(vision_model):
        input_name = vision_model.get_inputs()[0].name
        try:
            import numpy as np  # type: ignore

            pixel_values: Any = np.asarray([rgb_tensor_chw], dtype=np.float32)
        except Exception:
            pixel_values = [rgb_tensor_chw]
        outputs = vision_model.run(None, {input_name: pixel_values})
        logits = outputs[0][0]
        probs = _softmax_2d(logits)
        return float(probs[pos_idx])

    import torch

    dev = next(vision_model.parameters()).device
    tensor = torch.tensor([rgb_tensor_chw], dtype=torch.float32, device=dev)
    with torch.no_grad():
        logits = vision_model(tensor)
        probs_np = torch.softmax(logits, dim=-1).detach().cpu().numpy()
    return float(probs_np[0, pos_idx])
