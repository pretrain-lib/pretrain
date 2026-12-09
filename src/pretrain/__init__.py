"""
╭─╮╭─╮╭─╴╶┬╴╭─╮╭─╮╷╭╮╷
├─╯├┬╯├╴  │ ├┬╯├─┤││╰┤
╵  ╵╰╴╰─╴ ╵ ╵╰╴╵ ╵╵╵ ╵

pretrain — build, pretrain and fine-tune AI models, convert weights, and test your GPU.

Quick tour::

    import pretrain

    pretrain.gpu_report()                                   # what can my GPU train?
    pretrain.check_corpus(["corpus/", "hf:roneneldan/TinyStories"], params="50M")  # enough data?
    model, tok = pretrain.pretrain_text("corpus.txt", preset="small", max_steps=2000)
    pretrain.finetune_text("Qwen/Qwen2.5-0.5B", "chat.jsonl", method="lora")
    img = pretrain.train_text_to_image("images/", preset="small", max_steps=5000)
    pretrain.convert("model.safetensors", "model.gguf", quant="q8_0")

Heavy submodules are imported lazily, so ``import pretrain`` is fast.
"""
from importlib import import_module
from typing import Any

from ._version import __version__

_LAZY = {
    # models
    "PretrainLM": "pretrain.models",
    "TransformerConfig": "pretrain.models",
    "TextToImageModel": "pretrain.models",
    "DiffusionConfig": "pretrain.models",
    "build_text_model": "pretrain.models",
    "build_image_model": "pretrain.models",
    "load_model": "pretrain.models",
    "TEXT_PRESETS": "pretrain.models",
    "IMAGE_PRESETS": "pretrain.models",
    # training
    "Trainer": "pretrain.training",
    "TrainConfig": "pretrain.training",
    "pretrain_text": "pretrain.training",
    "finetune_text": "pretrain.training",
    "merge_lora": "pretrain.training",
    "train_text_to_image": "pretrain.training",
    "finetune_text_to_image": "pretrain.training",
    # formats
    "load_state_dict": "pretrain.formats",
    "save_state_dict": "pretrain.formats",
    "convert": "pretrain.formats",
    "inspect": "pretrain.formats",
    # hardware
    "gpu_report": "pretrain.hardware",
    "probe_max_text_model": "pretrain.hardware",
    "check_corpus": "pretrain.training",
    "text_model_config": "pretrain.training",
    "check_data": "pretrain.datacheck",
    "LOGO": "pretrain.logo",
    "push_to_hub": "pretrain.hub",
    # data / tokenizers
    "TokenDataset": "pretrain.data",
    "SFTDataset": "pretrain.data",
    "ImageCaptionDataset": "pretrain.data",
    "ByteTokenizer": "pretrain.tokenizers",
    "train_bpe_tokenizer": "pretrain.tokenizers",
    "load_tokenizer": "pretrain.tokenizers",
}

__all__ = ["__version__", *_LAZY]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        value = getattr(import_module(_LAZY[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pretrain' has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
