"""One-call recipes: pretrain from scratch or fine-tune (full / LoRA / QLoRA), text or image."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
from tqdm.auto import tqdm

from ..data import (
    ImageCaptionDataset,
    PadCollator,
    Seq2SeqDataset,
    SFTDataset,
    TokenDataset,
    image_collate,
    load_records,
    tokenize_corpus,
)
from ..models import TEXT_PRESETS, PretrainLM, TransformerConfig, TextToImageModel, build_image_model, build_text_model
from ..tokenizers import ByteTokenizer, load_tokenizer, tokenizer_vocab_size, train_bpe_tokenizer
from ..utils import bf16_supported, get_device
from .trainer import Trainer, TrainConfig


def _train_config(output_dir: str, defaults: Dict[str, Any], overrides: Dict[str, Any]) -> TrainConfig:
    known = set(TrainConfig.__dataclass_fields__)
    bad = [k for k in overrides if k not in known]
    if bad:
        raise TypeError(f"Unknown training options: {bad}. Valid: {sorted(known)}")
    cfg = dict(defaults)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    cfg["output_dir"] = output_dir
    return TrainConfig(**cfg)


# ======================================================================================
# Text: pretraining from scratch
# ======================================================================================
def _resolve_tokenizer(data, tokenizer, out: Path, bpe_vocab_size: int, text_field=None,
                       bpe_max_docs: int = 200_000):
    if isinstance(tokenizer, str) and tokenizer == "bpe":
        import itertools

        from ..data import _expand, _is_path, iter_documents

        docs = data if isinstance(data, (list, tuple)) else [data]
        if all(_is_path(d) for d in docs):
            files = _expand(docs)
            if all(f.suffix.lower() in (".txt", ".md", ".text") for f in files):
                return train_bpe_tokenizer(files, vocab_size=bpe_vocab_size, save_to=out / "tokenizer")
        texts = itertools.islice(iter_documents(data, text_field=text_field), bpe_max_docs)
        return train_bpe_tokenizer(texts, vocab_size=bpe_vocab_size, save_to=out / "tokenizer")
    if isinstance(tokenizer, str):
        return load_tokenizer(tokenizer)
    return tokenizer


def text_model_config(preset: str = "small", vocab_size: int = 32000, params=None, **arch):
    """Config from a preset, a target parameter count (``params="50M"``), and/or explicit sizes
    (``dim``, ``n_layers``, ``n_heads``, ``n_kv_heads``, ``hidden_dim``, ``max_seq_len`` ...)."""
    from ..models.transformer import config_for_params, text_config

    arch = {k: v for k, v in arch.items() if v is not None}
    if params is not None:
        return config_for_params(params, vocab_size=vocab_size, **arch)
    if "dim" in arch and "n_heads" not in arch:
        arch["n_heads"] = max(1, arch["dim"] // 64)
    if "n_heads" in arch and "n_kv_heads" not in arch:
        arch["n_kv_heads"] = arch["n_heads"]
    if "dim" in arch and "hidden_dim" not in arch:
        arch["hidden_dim"] = None  # recompute from the new width
        cfg = dict(TEXT_PRESETS[preset])
        cfg.pop("hidden_dim", None)
        cfg.update(arch)
        cfg["vocab_size"] = vocab_size
        return TransformerConfig(**{k: v for k, v in cfg.items() if v is not None})
    return text_config(preset, vocab_size=vocab_size, **arch)


def check_corpus(data, preset: str = "small", params=None, tokenizer="byte", seq_len: int = 512,
                 max_steps=None, batch_size: int = 16, grad_accum: int = 1, max_tokens=None,
                 text_field=None, cache_dir: Optional[str] = None, verbose: bool = True, **arch):
    """Tokenize ``data`` and report whether it is enough for the chosen model size.

    Returns a :class:`pretrain.datacheck.DataCheck`.
    """
    from ..data import source_fingerprint
    from ..datacheck import check_data

    out = Path(cache_dir or ".pretrain_cache")
    tok = _resolve_tokenizer(data, tokenizer, out, 16000, text_field)
    fp = source_fingerprint(data, getattr(tok, "name_or_path", getattr(tok, "name", "")), max_tokens, text_field)
    tokens = tokenize_corpus(data, tok, cache=out / f"tokens-{fp}.npy", max_tokens=max_tokens,
                             text_field=text_field)
    cfg = text_model_config(preset, tokenizer_vocab_size(tok), params=params, **arch)
    res = check_data(len(tokens), cfg.num_params(), max_steps=max_steps, batch_size=batch_size,
                     seq_len=seq_len, grad_accum=grad_accum, vocab_size=tokenizer_vocab_size(tok))
    if verbose:
        tqdm.write(res.summary())
    return res


def pretrain_text(
    data,
    preset: str = "small",
    tokenizer: Union[str, Any] = "byte",
    output_dir: str = "runs/text",
    seq_len: int = 512,
    val_fraction: float = 0.01,
    bpe_vocab_size: int = 16000,
    params=None,
    dim: Optional[int] = None,
    n_layers: Optional[int] = None,
    n_heads: Optional[int] = None,
    n_kv_heads: Optional[int] = None,
    hidden_dim: Optional[int] = None,
    model_overrides: Optional[Dict[str, Any]] = None,
    max_tokens: Optional[int] = None,
    text_field: Optional[str] = None,
    data_check: str = "warn",
    sample_prompt: Optional[str] = None,
    **train_kwargs,
):
    """Train a text model from scratch on your own text and/or Hugging Face datasets.

    Args:
        data: a file, folder, raw string, ``"hf:<repo>[:<config>][@<split>][#<field>]"``, or a
            **list mixing any of these**, e.g.
            ``["my_corpus/", "hf:roneneldan/TinyStories", "hf:wikimedia/wikipedia:20231101.ro"]``.
            Hub datasets are streamed, so set ``max_tokens`` for very large ones.
        preset: starting size from :data:`pretrain.models.TEXT_PRESETS`.
        params: target parameter count instead of a preset, e.g. ``"50M"`` or ``1.2e9``.
        dim, n_layers, n_heads, n_kv_heads, hidden_dim: set the architecture yourself
            (override the preset).
        tokenizer: ``"byte"`` (no training), ``"bpe"`` (train one on ``data``), a folder, or a Hub id.
        seq_len: context length used for training.
        max_tokens: stop reading data after this many tokens.
        data_check: ``"warn"`` (default) prints whether the data is enough for the model size,
            ``"error"`` refuses to train when it clearly is not, ``"off"`` skips the check.
        **train_kwargs: any :class:`TrainConfig` field (``max_steps``, ``batch_size``, ``lr``,
            ``precision``, ``compile``, ``gradient_checkpointing``...).

    Returns:
        ``(model, tokenizer)``. The model is also saved to ``output_dir/final``.
    """
    from ..data import source_fingerprint
    from ..datacheck import check_data
    from ..logo import print_banner

    if train_kwargs.get("progress", True):
        print_banner("train text from scratch")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = _resolve_tokenizer(data, tokenizer, out, bpe_vocab_size, text_field)
    fp = source_fingerprint(data, getattr(tok, "name_or_path", getattr(tok, "name", "")),
                            tokenizer_vocab_size(tok), max_tokens, text_field)
    tokens = tokenize_corpus(data, tok, cache=out / f"tokens-{fp}.npy", max_tokens=max_tokens,
                             text_field=text_field)
    tqdm.write(f"[pretrain] corpus: {len(tokens):,} tokens")

    arch = dict(model_overrides or {})
    arch.update({k: v for k, v in dict(dim=dim, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv_heads,
                                       hidden_dim=hidden_dim).items() if v is not None})
    base_ctx = TEXT_PRESETS.get(preset, {}).get("max_seq_len", seq_len)
    arch.setdefault("max_seq_len", max(seq_len, base_ctx))
    cfg = text_model_config(preset, tokenizer_vocab_size(tok), params=params, **arch)
    model = PretrainLM(cfg)
    tqdm.write(f"[pretrain] model: {cfg.num_params():,} params  dim={cfg.dim} layers={cfg.n_layers} "
               f"heads={cfg.n_heads}/{cfg.n_kv_heads} mlp={cfg.hidden_dim} ctx={cfg.max_seq_len}")

    defaults = dict(lr=6e-4, weight_decay=0.1, batch_size=16)
    if data_check != "off":
        chk = check_data(len(tokens), cfg.num_params(), max_steps=train_kwargs.get("max_steps"),
                         batch_size=train_kwargs.get("batch_size", defaults["batch_size"]), seq_len=seq_len,
                         grad_accum=train_kwargs.get("grad_accum", 1), vocab_size=cfg.vocab_size)
        tqdm.write(chk.summary())
        (out / "data_check.json").write_text(json.dumps(chk.to_dict(), indent=2))
        if data_check == "error" and chk.verdict in ("far-too-little", "too-little"):
            raise ValueError("Not enough data for this model size (see the data check above). "
                             "Use a smaller model, add data, or pass data_check='warn'.")

    ds = TokenDataset(tokens, seq_len)
    train_ds, val_ds = ds.split(val_fraction) if val_fraction and len(ds) > 20 else (ds, None)
    eos = getattr(tok, "eos_token_id", None)

    def sample_fn(m, step):
        prompt = sample_prompt or "\n"
        ids = torch.tensor([list(tok.encode(prompt))], device=next(m.parameters()).device)
        if ids.numel() == 0:
            return
        txt = tok.decode(m.generate(ids, max_new_tokens=64, eos_token_id=eos)[0].tolist())
        tqdm.write(f"[sample @ {step}] {txt!r}")

    defaults["eval_every"] = 500 if val_ds is not None else 0
    tcfg = _train_config(output_dir, defaults, train_kwargs)
    trainer = Trainer(model, train_ds, tcfg, eval_dataset=val_ds,
                      save_fn=lambda m, p: m.save_pretrained(p, tokenizer=tok), sample_fn=sample_fn)
    trainer.train()
    return model, tok


# ======================================================================================
# Text: fine-tuning (full / LoRA / QLoRA) of HF or pretrain models
# ======================================================================================
def _load_text_model(model, method: str, device: torch.device):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM

    if not isinstance(model, (str, Path)):
        return model
    p = Path(str(model))
    if p.is_dir() and (p / "config.json").exists() and \
            json.loads((p / "config.json").read_text()).get("pretrain_model_type") == "text":
        return PretrainLM.from_pretrained(p).to_hf()
    cfg = AutoConfig.from_pretrained(str(model))
    cls = AutoModelForSeq2SeqLM if getattr(cfg, "is_encoder_decoder", False) else AutoModelForCausalLM
    kwargs: Dict[str, Any] = {}
    half = torch.bfloat16 if bf16_supported(device) else torch.float16
    if method == "qlora":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=half)
        kwargs["device_map"] = {"": 0}
    elif method == "lora" and device.type == "cuda":
        kwargs["dtype"] = half  # frozen base in half precision, adapters in fp32
    try:
        return cls.from_pretrained(str(model), **kwargs)
    except TypeError:
        if "dtype" in kwargs:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
        return cls.from_pretrained(str(model), **kwargs)


def finetune_text(
    model,
    data,
    method: str = "lora",
    tokenizer=None,
    output_dir: str = "runs/finetune",
    max_length: int = 1024,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Union[str, List[str]] = "all-linear",
    merge: bool = False,
    train_on_prompt: bool = False,
    val_fraction: float = 0.0,
    **train_kwargs,
):
    """Fine-tune a causal LM or seq2seq (text-to-text) model.

    Args:
        model: Hub id (``"Qwen/Qwen2.5-0.5B"``), local folder (HF or pretrain), or a model object.
        data: .jsonl/.json/.csv/.txt file(s) or folder, list of dicts, or ``"hf:<dataset>"``.
            Records can be ``{"prompt","response"}``, ``{"instruction","input","output"}``,
            ``{"messages":[...]}`` (chat) or ``{"text"}``.
        method: ``"lora"``, ``"qlora"`` (4-bit base, needs bitsandbytes + CUDA) or ``"full"``.
        merge: after LoRA training, also save a merged full model to ``output_dir/final/merged``.

    Returns:
        ``(model, tokenizer)`` – a PEFT model for LoRA/QLoRA.
    """
    method = method.lower()
    if method not in ("lora", "qlora", "full"):
        raise ValueError("method must be 'lora', 'qlora' or 'full'")
    device = get_device(train_kwargs.get("device"))
    src = model
    model = _load_text_model(model, method, device)
    if tokenizer is None:
        if isinstance(src, (str, Path)):
            tokenizer = load_tokenizer(src)
        else:
            raise ValueError("Pass tokenizer= when giving a model object")
    elif isinstance(tokenizer, str):
        tokenizer = load_tokenizer(tokenizer)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    is_s2s = bool(getattr(getattr(model, "config", None), "is_encoder_decoder", False))
    records = load_records(data)
    ds = Seq2SeqDataset(records, tokenizer, max_source_length=max_length) if is_s2s \
        else SFTDataset(records, tokenizer, max_length=max_length, train_on_prompt=train_on_prompt)
    if len(ds) == 0:
        raise ValueError("No usable training records found")
    val_ds = None
    if val_fraction and len(ds) > 10:
        n_val = max(1, int(len(ds) * val_fraction))
        ds, val_ds = torch.utils.data.random_split(ds, [len(ds) - n_val, n_val])

    if method in ("lora", "qlora"):
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

        if method == "qlora":
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=bool(train_kwargs.get("gradient_checkpointing")))
        lcfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                          target_modules=target_modules,
                          task_type=TaskType.SEQ_2_SEQ_LM if is_s2s else TaskType.CAUSAL_LM)
        model = get_peft_model(model, lcfg)
        for p in model.parameters():  # adapters in fp32 for stable updates
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
        defaults = dict(lr=2e-4, weight_decay=0.0, batch_size=4, betas=(0.9, 0.999), schedule="cosine")
    else:
        defaults = dict(lr=2e-5, weight_decay=0.0, batch_size=4, betas=(0.9, 0.999), schedule="cosine")

    def save_fn(m, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        m.save_pretrained(str(out))
        if hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(out))
        if merge and method in ("lora", "qlora"):
            merged = m.merge_and_unload() if method == "lora" else None
            if merged is None:
                tqdm.write("[pretrain] merging a 4-bit QLoRA model is lossy; reload the base in bf16 "
                           "and call pretrain.finetune.merge_lora() instead")
            else:
                merged.save_pretrained(str(out / "merged"))
                if hasattr(tokenizer, "save_pretrained"):
                    tokenizer.save_pretrained(str(out / "merged"))

    cfg = _train_config(output_dir, defaults, train_kwargs)
    trainer = Trainer(model, ds, cfg, eval_dataset=val_ds, collate_fn=PadCollator(pad_id), save_fn=save_fn)
    trainer.train()
    return model, tokenizer


def merge_lora(base_model: str, adapter_dir: str, output_dir: str, dtype: str = "bf16"):
    """Merge a saved LoRA adapter into its base model and save a standalone model."""
    from peft import AutoPeftModelForCausalLM

    from ..utils import to_dtype

    model = AutoPeftModelForCausalLM.from_pretrained(adapter_dir, dtype=to_dtype(dtype))
    merged = model.merge_and_unload()
    merged.save_pretrained(output_dir)
    try:
        load_tokenizer(adapter_dir).save_pretrained(output_dir)
    except Exception:
        load_tokenizer(base_model).save_pretrained(output_dir)
    return merged


# ======================================================================================
# Images
# ======================================================================================
def _image_loss(snr_gamma, cond_dropout, noise_offset):
    def loss_fn(model, batch):
        return model.training_loss(batch["pixel_values"], batch["prompts"], cond_dropout=cond_dropout,
                                   snr_gamma=snr_gamma, noise_offset=noise_offset)
    return loss_fn


def _image_sampler(output_dir: Path, prompts: Sequence[str], steps: int = 30):
    def sample_fn(model, step):
        imgs = model.generate(list(prompts), num_inference_steps=steps, seed=0, progress=False)
        d = output_dir / "samples"
        d.mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(imgs):
            im.save(d / f"step{step:07d}_{i}.png")
        tqdm.write(f"[sample @ {step}] wrote {len(imgs)} images to {d}")
    return sample_fn


def train_text_to_image(
    data: str,
    preset: str = "small",
    output_dir: str = "runs/image",
    resolution: Optional[int] = None,
    sample_prompts: Optional[Sequence[str]] = None,
    snr_gamma: Optional[float] = 5.0,
    cond_dropout: float = 0.1,
    noise_offset: float = 0.0,
    model_overrides: Optional[Dict[str, Any]] = None,
    **train_kwargs,
) -> TextToImageModel:
    """Train a text-to-image diffusion model from scratch on a folder of captioned images."""
    overrides = dict(model_overrides or {})
    if resolution:
        overrides["resolution"] = resolution
    model = build_image_model(preset, **overrides)
    ds = ImageCaptionDataset(data, resolution=model.config.resolution)
    if not sample_prompts:
        sample_prompts = [ds.items[i][1] for i in range(min(4, len(ds)))]
    cfg = _train_config(output_dir, dict(lr=1e-4, weight_decay=0.01, batch_size=16, betas=(0.9, 0.999),
                                         ema_decay=0.999, max_grad_norm=1.0), train_kwargs)
    trainer = Trainer(model, ds, cfg, collate_fn=image_collate,
                      loss_fn=_image_loss(snr_gamma, cond_dropout, noise_offset),
                      sample_fn=_image_sampler(Path(output_dir), sample_prompts))
    trainer.train()
    return model


def finetune_text_to_image(
    model: Union[str, TextToImageModel],
    data: str,
    method: str = "lora",
    output_dir: str = "runs/image-finetune",
    resolution: Optional[int] = None,
    lora_r: int = 16,
    lora_alpha: Optional[int] = None,
    train_text_encoder: bool = False,
    snr_gamma: Optional[float] = 5.0,
    cond_dropout: float = 0.05,
    sample_prompts: Optional[Sequence[str]] = None,
    **train_kwargs,
) -> TextToImageModel:
    """Fine-tune a Stable-Diffusion-style model (Hub id / folder) or a pretrain image model.

    ``method="lora"`` trains LoRA adapters on the UNet attention layers and saves
    ``pytorch_lora_weights.safetensors`` loadable with ``pipe.load_lora_weights(...)``.
    ``method="full"`` trains the whole UNet.
    """
    method = method.lower()
    device = get_device(train_kwargs.get("device"))
    if isinstance(model, str):
        model = TextToImageModel.from_pretrained(model)
    if not train_text_encoder:
        model.text_encoder.requires_grad_(False)
    half = torch.bfloat16 if bf16_supported(device) else torch.float16
    if device.type == "cuda":
        if model.vae is not None:
            model.vae.to(half)
        if not train_text_encoder:
            model.text_encoder.to(half)
    if method == "lora":
        from peft import LoraConfig

        model.unet.requires_grad_(False)
        if device.type == "cuda":
            model.unet.to(half)
        model.unet.add_adapter(LoraConfig(r=lora_r, lora_alpha=lora_alpha or lora_r,
                                          init_lora_weights="gaussian",
                                          target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
        for p in model.unet.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        defaults = dict(lr=1e-4, weight_decay=0.0, batch_size=4, betas=(0.9, 0.999))
    elif method == "full":
        defaults = dict(lr=1e-5, weight_decay=0.01, batch_size=4, betas=(0.9, 0.999), ema_decay=0.9999)
    else:
        raise ValueError("method must be 'lora' or 'full'")
    ds = ImageCaptionDataset(data, resolution=resolution or model.config.resolution)
    if not sample_prompts:
        sample_prompts = [ds.items[0][1]]

    def save_fn(m: TextToImageModel, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        if method == "lora":
            from diffusers import StableDiffusionPipeline
            from diffusers.utils import convert_state_dict_to_diffusers
            from peft.utils import get_peft_model_state_dict

            layers = convert_state_dict_to_diffusers(get_peft_model_state_dict(m.unet))
            StableDiffusionPipeline.save_lora_weights(str(out), unet_lora_layers=layers, safe_serialization=True)
        elif m.vae is not None and not m.is_native_text:
            m.to_pipeline().save_pretrained(str(out))
        else:
            m.save_pretrained(out)

    cfg = _train_config(output_dir, defaults, train_kwargs)
    trainer = Trainer(model, ds, cfg, collate_fn=image_collate,
                      loss_fn=_image_loss(snr_gamma, cond_dropout, 0.0), save_fn=save_fn,
                      sample_fn=_image_sampler(Path(output_dir), sample_prompts))
    trainer.train()
    return model
