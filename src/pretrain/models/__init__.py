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
    """Load a model saved by this library (text or image): a local folder or a Hub repo id."""
    import json

    from ..hub import resolve_model_path

    p = resolve_model_path(path)
    if p is None:
        raise ValueError(f"{path} is not a pretrain model folder or a Hub repo in pretrain format. "
                         "For regular transformers models use AutoModelForCausalLM.from_pretrained.")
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
