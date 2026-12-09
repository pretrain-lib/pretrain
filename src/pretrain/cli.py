"""Command line interface: ``pretrain <command> ...`` (run ``pretrain -h``)."""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional


def _add_train_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("training")
    g.add_argument("--out", "-o", dest="output_dir", required=True, help="output folder")
    g.add_argument("--steps", dest="max_steps", type=int, help="optimizer steps (overrides --epochs)")
    g.add_argument("--epochs", type=float)
    g.add_argument("--batch-size", "-b", type=int)
    g.add_argument("--grad-accum", type=int)
    g.add_argument("--lr", type=float)
    g.add_argument("--warmup-steps", type=int)
    g.add_argument("--schedule", choices=["cosine", "linear", "constant"])
    g.add_argument("--weight-decay", type=float)
    g.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"])
    g.add_argument("--model-dtype", choices=["fp32", "bf16", "fp16"], help="store weights in this dtype")
    g.add_argument("--optimizer", choices=["adamw", "adamw8bit", "adafactor", "sgd"])
    g.add_argument("--compile", action="store_true", default=None, help="use torch.compile")
    g.add_argument("--grad-ckpt", dest="gradient_checkpointing", action="store_true", default=None,
                   help="gradient checkpointing (less memory, ~30%% slower)")
    g.add_argument("--ema", dest="ema_decay", type=float, help="EMA decay, e.g. 0.999")
    g.add_argument("--eval-every", type=int)
    g.add_argument("--save-every", type=int)
    g.add_argument("--log-every", type=int)
    g.add_argument("--workers", dest="num_workers", type=int)
    g.add_argument("--seed", type=int)
    g.add_argument("--device", help="cuda, cuda:1, mps, cpu (default: auto)")
    g.add_argument("--distributed", action="store_true", default=None,
                   help="multi-GPU via accelerate (launch with `accelerate launch -m pretrain.cli ...`)")
    g.add_argument("--resume", dest="resume_from", help="checkpoint folder to resume from")


_TRAIN_KEYS = ["output_dir", "max_steps", "epochs", "batch_size", "grad_accum", "lr", "warmup_steps",
               "schedule", "weight_decay", "precision", "model_dtype", "optimizer", "compile",
               "gradient_checkpointing", "ema_decay", "eval_every", "save_every", "log_every",
               "num_workers", "seed", "device", "distributed", "resume_from"]


def _train_kwargs(a) -> dict:
    return {k: getattr(a, k) for k in _TRAIN_KEYS if getattr(a, k, None) is not None and k != "output_dir"}


def _add_text_data_args(s: argparse.ArgumentParser) -> None:
    g = s.add_argument_group("data")
    g.add_argument("--data", "-d", nargs="+", default=[],
                   help="files/folders/raw text, or hf:<repo>[:<config>][@<split>][#<field>]")
    g.add_argument("--hf-dataset", "--hf", dest="hf_datasets", action="append", default=[],
                   metavar="REPO[:CONFIG][@SPLIT][#FIELD]",
                   help="a Hugging Face dataset to add (repeat for several, e.g. --hf roneneldan/TinyStories)")
    g.add_argument("--text-field", help="column holding the text (default: text/content/...)")
    g.add_argument("--max-tokens", type=_count, help="stop reading data after this many tokens (e.g. 500M)")
    g.add_argument("--tokenizer", default="byte", help="byte | bpe | <folder or Hub id>")
    g.add_argument("--bpe-vocab", type=int, default=16000)
    g.add_argument("--seq-len", type=int, default=512)
    m = s.add_argument_group("model size (pick a preset, a parameter count, or set the shape)")
    m.add_argument("--preset", default="small", help="tiny mini small base medium large 1b 3b 7b")
    m.add_argument("--params", help="target parameter count, e.g. 25M, 350M, 1.3B (designs the shape for you)")
    m.add_argument("--dim", type=int, help="hidden size")
    m.add_argument("--layers", dest="n_layers", type=int, help="number of transformer blocks")
    m.add_argument("--heads", dest="n_heads", type=int, help="attention heads (default dim/64)")
    m.add_argument("--kv-heads", dest="n_kv_heads", type=int, help="key/value heads for grouped-query attention")
    m.add_argument("--mlp-dim", dest="hidden_dim", type=int, help="MLP width (default ~2.67x dim)")
    m.add_argument("--ctx", dest="max_seq_len", type=int, help="max context length of the model")


def _count(v: str) -> int:
    from .models.transformer import parse_param_count

    return parse_param_count(v)


def _text_sources(a) -> list:
    data = list(a.data) + [h if h.startswith("hf:") else "hf:" + h for h in a.hf_datasets]
    if not data:
        raise SystemExit("pretrain: give --data and/or --hf-dataset")
    return data


def _arch(a) -> dict:
    return {k: getattr(a, k) for k in ("dim", "n_layers", "n_heads", "n_kv_heads", "hidden_dim", "max_seq_len")
            if getattr(a, k, None) is not None}


def build_parser() -> argparse.ArgumentParser:
    from ._version import __version__
    from .logo import LOGO

    p = argparse.ArgumentParser(prog="pretrain", formatter_class=argparse.RawDescriptionHelpFormatter,
                                description=f"{LOGO}  v{__version__}\n\nBuild, train, fine-tune, convert, benchmark.")
    p.add_argument("--version", action="version", version=f"{LOGO}\npretrain {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("gpu", help="test your GPU and list which models it can train")
    s.add_argument("--device")
    s.add_argument("--quick", action="store_true", help="shorter benchmark")
    s.add_argument("--probe", action="store_true", help="also run real training steps on growing models")
    s.add_argument("--seq-len", type=int, default=2048)
    s.add_argument("--json", action="store_true", help="print JSON instead of a table")

    sub.add_parser("presets", help="list model presets")

    s = sub.add_parser("train-text", help="pretrain a text model from scratch")
    _add_text_data_args(s)
    s.add_argument("--data-check", choices=["warn", "error", "off"], default="warn",
                   help="check whether the data is enough for the model size (default: warn)")
    s.add_argument("--sample-prompt")
    _add_train_args(s)

    s = sub.add_parser("check-data", help="is my corpus / are my datasets enough for this model size?")
    _add_text_data_args(s)
    s.add_argument("--steps", dest="max_steps", type=int, help="planned optimizer steps (to count epochs)")
    s.add_argument("--batch-size", "-b", type=int, default=16)
    s.add_argument("--grad-accum", type=int, default=1)
    s.add_argument("--cache-dir", default=".pretrain_cache")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("finetune", help="fine-tune a text model (LoRA / QLoRA / full)")
    s.add_argument("--model", "-m", required=True, help="Hub id or local folder")
    s.add_argument("--data", "-d", nargs="+", required=True)
    s.add_argument("--method", default="lora", choices=["lora", "qlora", "full"])
    s.add_argument("--max-length", type=int, default=1024)
    s.add_argument("--lora-r", type=int, default=16)
    s.add_argument("--lora-alpha", type=int, default=32)
    s.add_argument("--target-modules", default="all-linear", help="comma list or all-linear")
    s.add_argument("--merge", action="store_true", help="also save a merged model")
    s.add_argument("--val-fraction", type=float, default=0.0)
    _add_train_args(s)

    s = sub.add_parser("train-image", help="train a text-to-image diffusion model from scratch")
    s.add_argument("--data", "-d", required=True, help="folder of images with captions")
    s.add_argument("--preset", default="small")
    s.add_argument("--resolution", type=int)
    s.add_argument("--sample-prompt", action="append")
    _add_train_args(s)

    s = sub.add_parser("finetune-image", help="fine-tune a Stable-Diffusion-style model (LoRA / full)")
    s.add_argument("--model", "-m", required=True)
    s.add_argument("--data", "-d", required=True)
    s.add_argument("--method", default="lora", choices=["lora", "full"])
    s.add_argument("--resolution", type=int)
    s.add_argument("--lora-r", type=int, default=16)
    s.add_argument("--sample-prompt", action="append")
    _add_train_args(s)

    s = sub.add_parser("generate", help="generate text or images from a trained model")
    s.add_argument("--model", "-m", required=True, help="folder saved by pretrain, or an HF model")
    s.add_argument("--prompt", "-p", required=True)
    s.add_argument("--max-new-tokens", type=int, default=200)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--top-k", type=int, default=50)
    s.add_argument("--top-p", type=float, default=0.95)
    s.add_argument("--steps", type=int, default=50, help="image sampling steps")
    s.add_argument("--guidance", type=float, default=5.0)
    s.add_argument("--n", type=int, default=1, help="number of images")
    s.add_argument("--seed", type=int)
    s.add_argument("--out", default="samples", help="folder for images")
    s.add_argument("--device")

    s = sub.add_parser("convert", help="convert weights between .pt/.npz/.safetensors/.gguf")
    s.add_argument("src")
    s.add_argument("dst")
    s.add_argument("--dtype", help="cast floats: fp32 | fp16 | bf16")
    s.add_argument("--quant", help="GGUF type: f32 f16 bf16 q8_0 q4_0 q4_1 q5_0 q5_1 ...")
    s.add_argument("--arch", default="pretrain", help="GGUF general.architecture")

    s = sub.add_parser("inspect", help="show tensors, shapes, dtypes and metadata of a weight file")
    s.add_argument("path")
    s.add_argument("--rows", type=int, default=50)
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("export-hf", help="export a pretrain text model as a Hugging Face Llama folder")
    s.add_argument("--model", "-m", required=True)
    s.add_argument("--out", "-o", required=True)

    s = sub.add_parser("push", help="upload a trained model folder to the Hugging Face Hub")
    s.add_argument("--model", "-m", required=True, help="e.g. runs/my-lm/final")
    s.add_argument("--repo", required=True, help="your-name/model-name")
    s.add_argument("--public", action="store_true", help="make the repo public (default: private)")
    s.add_argument("--hf-format", action="store_true",
                   help="upload the standard Llama export so transformers and other tools can open it too")

    s = sub.add_parser("merge-lora", help="merge a LoRA adapter into its base model")
    s.add_argument("--base", required=True)
    s.add_argument("--adapter", required=True)
    s.add_argument("--out", "-o", required=True)
    s.add_argument("--dtype", default="bf16")
    return p


def _cmd_presets(_):
    from .models import IMAGE_PRESETS, TEXT_PRESETS, text_config
    from .utils import human_number

    print("text presets (32k vocab):")
    for name in TEXT_PRESETS:
        c = text_config(name)
        print(f"  {name:<8} {human_number(c.num_params()):>8} params  dim={c.dim} layers={c.n_layers} "
              f"heads={c.n_heads}/{c.n_kv_heads} ctx={c.max_seq_len}")
    print("image presets:")
    for name, c in IMAGE_PRESETS.items():
        space = "latent" if c.get("vae") else "pixel"
        print(f"  {name:<13} {space:<6} {c['resolution']}px  channels={list(c['block_out_channels'])} "
              f"text={c.get('text_encoder', 'native')}")


def _cmd_generate(a):
    import torch
    from pathlib import Path

    from .utils import get_device

    from .hub import resolve_model_path

    dev = get_device(a.device)
    p = resolve_model_path(a.model) or Path(a.model)
    is_image = (p / "pretrain_config.json").exists() or (p / "model_index.json").exists() or (p / "unet").exists()
    if not is_image and not p.exists():
        try:  # a diffusers model on the Hub?
            from huggingface_hub import hf_hub_download

            hf_hub_download(a.model, "model_index.json")
            is_image = True
        except Exception:
            pass
    if is_image:
        from .models import TextToImageModel

        m = TextToImageModel.from_pretrained(str(p) if p.exists() else a.model, device=dev)
        if dev.type == "cuda":
            m = m.half()
        imgs = m.generate([a.prompt] * a.n, num_inference_steps=a.steps, guidance_scale=a.guidance, seed=a.seed)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(imgs):
            f = Path(a.out) / f"image_{i}.png"
            im.save(f)
            print(f)
        return
    if a.seed is not None:
        torch.manual_seed(a.seed)
    cfg = json.loads((p / "config.json").read_text()) if (p / "config.json").exists() else {}
    from .tokenizers import load_tokenizer

    if cfg.get("pretrain_model_type") == "text":
        from .models import PretrainLM

        model = PretrainLM.from_pretrained(p, device=dev)
        tok = load_tokenizer(p)
        ids = torch.tensor([list(tok.encode(a.prompt))], device=dev)
        out = model.generate(ids, max_new_tokens=a.max_new_tokens, temperature=a.temperature,
                             top_k=a.top_k, top_p=a.top_p, eos_token_id=getattr(tok, "eos_token_id", None))
        print(tok.decode(out[0].tolist()))
        return
    from transformers import AutoModelForCausalLM

    if (p / "adapter_config.json").exists():
        from peft import AutoPeftModelForCausalLM as Auto
    else:
        Auto = AutoModelForCausalLM
    model = Auto.from_pretrained(a.model).to(dev)
    tok = load_tokenizer(a.model)
    enc = tok(a.prompt, return_tensors="pt").to(dev)
    out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=a.temperature > 0,
                         temperature=a.temperature, top_k=a.top_k, top_p=a.top_p)
    print(tok.decode(out[0], skip_special_tokens=True))


def main(argv: Optional[List[str]] = None) -> int:
    from .logo import print_banner

    a = build_parser().parse_args(argv)
    if a.cmd in ("gpu", "finetune", "train-image", "finetune-image") and not getattr(a, "json", False):
        print_banner({"gpu": "GPU test"}.get(a.cmd, a.cmd))
    if a.cmd == "gpu":
        from .hardware import gpu_report

        r = gpu_report(a.device, quick=a.quick, probe=a.probe, seq_len=a.seq_len, verbose=not a.json)
        if a.json:
            print(r.to_json())
    elif a.cmd == "presets":
        _cmd_presets(a)
    elif a.cmd == "train-text":
        from .training import pretrain_text

        data = _text_sources(a)
        pretrain_text(data if len(data) > 1 else data[0], preset=a.preset, tokenizer=a.tokenizer,
                      output_dir=a.output_dir, seq_len=a.seq_len, bpe_vocab_size=a.bpe_vocab,
                      params=a.params, model_overrides=_arch(a), max_tokens=a.max_tokens,
                      text_field=a.text_field, data_check=a.data_check, sample_prompt=a.sample_prompt,
                      **_train_kwargs(a))
    elif a.cmd == "check-data":
        from .training import check_corpus

        data = _text_sources(a)
        if not a.json:
            print_banner("data check")
        res = check_corpus(data if len(data) > 1 else data[0], preset=a.preset, params=a.params,
                           tokenizer=a.tokenizer, seq_len=a.seq_len, max_steps=a.max_steps,
                           batch_size=a.batch_size, grad_accum=a.grad_accum, max_tokens=a.max_tokens,
                           text_field=a.text_field, cache_dir=a.cache_dir, verbose=not a.json, **_arch(a))
        if a.json:
            print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 2
    elif a.cmd == "finetune":
        from .training import finetune_text

        tm = a.target_modules if a.target_modules == "all-linear" else a.target_modules.split(",")
        data = a.data[0] if len(a.data) == 1 else a.data
        finetune_text(a.model, data, method=a.method, output_dir=a.output_dir, max_length=a.max_length,
                      lora_r=a.lora_r, lora_alpha=a.lora_alpha, target_modules=tm, merge=a.merge,
                      val_fraction=a.val_fraction, **_train_kwargs(a))
    elif a.cmd == "train-image":
        from .training import train_text_to_image

        train_text_to_image(a.data, preset=a.preset, output_dir=a.output_dir, resolution=a.resolution,
                            sample_prompts=a.sample_prompt, **_train_kwargs(a))
    elif a.cmd == "finetune-image":
        from .training import finetune_text_to_image

        finetune_text_to_image(a.model, a.data, method=a.method, output_dir=a.output_dir,
                               resolution=a.resolution, lora_r=a.lora_r, sample_prompts=a.sample_prompt,
                               **_train_kwargs(a))
    elif a.cmd == "generate":
        _cmd_generate(a)
    elif a.cmd == "convert":
        from .formats import convert

        out = convert(a.src, a.dst, dtype=a.dtype, quant=a.quant, gguf_arch=a.arch)
        print(f"wrote {out}")
    elif a.cmd == "inspect":
        from .formats import inspect

        info = inspect(a.path, max_rows=a.rows, verbose=not a.json)
        if a.json:
            print(json.dumps(info, indent=2, default=str))
    elif a.cmd == "export-hf":
        from .models import PretrainLM
        from .tokenizers import load_tokenizer

        m = PretrainLM.from_pretrained(a.model)
        tok = load_tokenizer(a.model)
        m.save_hf(a.out, tokenizer=tok)
        print(f"wrote {a.out}")
    elif a.cmd == "push":
        from .hub import push_to_hub

        print(push_to_hub(a.model, a.repo, private=not a.public, hf_format=a.hf_format))
    elif a.cmd == "merge-lora":
        from .training import merge_lora

        merge_lora(a.base, a.adapter, a.out, dtype=a.dtype)
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
