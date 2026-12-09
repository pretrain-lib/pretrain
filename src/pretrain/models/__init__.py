"""Model builders: text-to-text transformers and text-to-image diffusion models."""
from .transformer import (
    TEXT_PRESETS,
    PretrainLM,
    TransformerConfig,
    build_text_model,
    text_config,
)
from .diffusion import (
    IMAGE_PRESETS,
    DiffusionConfig,
    TextToImageModel,
    build_image_model,
    image_config,
)


def load_model(path, device="cpu", dtype=None):
    """Load any model folder saved by this library (text or image)."""
    import json
    from pathlib import Path

    p = Path(path)
    if (p / "pretrain_config.json").exists():
        return TextToImageModel.from_pretrained(p, device=device, dtype=dtype)
    if (p / "config.json").exists():
        cfg = json.loads((p / "config.json").read_text())
        if cfg.get("pretrain_model_type") == "text":
            return PretrainLM.from_pretrained(p, device=device, dtype=dtype)
    raise ValueError(f"{path} is not a pretrain model folder")


__all__ = [
    "TEXT_PRESETS", "PretrainLM", "TransformerConfig", "build_text_model", "text_config",
    "IMAGE_PRESETS", "DiffusionConfig", "TextToImageModel", "build_image_model", "image_config",
    "load_model",
]
