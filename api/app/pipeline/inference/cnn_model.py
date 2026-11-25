"""Arquitetura e carregamento do modelo visual `FastViT` (`models/FastViT-GADF-42-Domain-Custom_20.pth`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

VISION_NUM_CLASSES: int = 2
FASTVIT_TIMM_MODEL_NAME: str = "fastvit_t8"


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
    Carrega os pesos de `models/FastViT-GADF-42-Domain-Custom_20.pth` na arquitetura `FastViT`.
    """
    import torch

    if not cnn_path.is_file():
        raise FileNotFoundError(f"Checkpoint do modelo visual FastViT não encontrado em: {cnn_path}")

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
