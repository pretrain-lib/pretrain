# AGENTS.md

How an AI coding agent (Claude Code, Codex, Cursor, Copilot and others) should use the `pretrain` library to **build, train, fine-tune and export models** for a user. This is not about changing the library's own code: install it from PyPI and use its CLI or Python API.

```bash
pip install pretrain                 # core
pip install "pretrain[all]"          # + bitsandbytes, for QLoRA and 8-bit AdamW
```

## The workflow

Follow these steps in order. Don't write a training script before steps 1 to 3.

1. **Find out the goal.** Model from scratch or fine-tune? Text or images? Chat model or plain text completion? What will it run on afterwards (transformers, llama.cpp / LM Studio / Ollama, an app)?
2. **Find out the hardware.** Run `pretrain gpu` (add `--probe` for real training steps) and read the "best option" table. Also note RAM and free disk. If you can't run it, ask the user for GPU model, VRAM, RAM and disk.
3. **Check the data.** For a model from scratch run `pretrain check-data` with the planned size and steps. Pick the model size from the data, not the other way round (about 20 tokens per parameter is compute-optimal).
4. **Pick settings for the GPU** (see "Settings by hardware" below).
5. **Do a smoke test first:** the same command with `--preset tiny` (or a small `--params`) and `--steps 20`, to check data loading, saving and generation in a minute.
6. **Run the real training** so it can be stopped and resumed (see "Long runs").
7. **Try the model** with `pretrain generate`, then **export** what the user needs (Hugging Face folder, GGUF, Hub upload).
8. **Tell the user** where the model is, how long training took or will take, and how to resume, use and export it.

## Choosing the model size

| tokens of data | sensible size | preset |
|---|---|---|
| under 20M | 1M or less | `tiny` (smoke tests) |
| 100M to 300M | 5M to 15M | `mini` |
| about 1B | about 40M to 50M | `small` |
| about 2B | about 100M | `base` |
| 6B to 7B | about 300M | `medium` |
| 20B or more | about 1B | `1b` |

- Use `--params 80M` (or `params="80M"`) for any size; the library designs the shape.
- Use `--dim --layers --heads --kv-heads --mlp-dim --ctx` only when the user asks for an exact shape. `dim` must divide by `heads`, and `heads` by `kv-heads`.
- Less data than this still trains, but the model memorizes. More than ~4 passes over the same data gains little; `check-data` warns about both.
- Be honest about time: a 1B model on a consumer GPU takes weeks to months for a few billion tokens. Say so before starting, and offer a smaller model.

## Settings by hardware

| GPU | precision | notes |
|---|---|---|
| RTX 30xx / 40xx / 50xx, A100, H100, L4 | `bf16` (or `auto`) | `--compile` helps on Linux |
| RTX 20xx, Tesla T4 (Colab) | `fp16` (or `auto`) | no bf16; fp16 uses loss scaling automatically |
| GTX 10xx (Pascal) | `fp16` (or `auto`) | no bf16, no tensor cores. Install `torch==2.14.0` from the cu126 index; newer torch builds dropped these cards |
| Apple Silicon (`mps`) | `auto` | no bitsandbytes, so no QLoRA or 8-bit AdamW |
| CPU only | `fp32` | only `tiny` / `mini` models are practical |

When memory is short, apply these in order until it fits:

1. `--grad-ckpt` (gradient checkpointing: much less activation memory, ~30% slower)
2. smaller `--batch-size` with a larger `--grad-accum` (same effective batch)
3. `--optimizer adamw8bit` (needs `pretrain[all]`), or `adafactor`
4. `--model-dtype bf16` (bf16 GPUs only)
5. shorter `--seq-len`
6. for fine-tuning: `full` → `lora` → `qlora`
7. a smaller model

Rough GPU memory for full training is about 16 bytes per parameter plus activations. LoRA needs about 2 bytes per parameter, QLoRA about 0.6.

## Recipes

### Text model from scratch

```bash
pretrain check-data --data corpus/ --hf roneneldan/TinyStories --params 50M --steps 10000 -b 32 --seq-len 512

pretrain train-text --data corpus/ --hf roneneldan/TinyStories --max-tokens 1B \
    --params 50M --tokenizer bpe --bpe-vocab 32000 --seq-len 512 \
    --steps 10000 --batch-size 32 --grad-accum 1 --precision auto --save-every 500 \
    --out runs/my-lm

pretrain generate --model runs/my-lm/final --prompt "Once upon a time"
```

```python
from pretrain import pretrain_text

model, tok = pretrain_text(
    ["corpus/", "hf:roneneldan/TinyStories"],
    params="50M", tokenizer="bpe", bpe_vocab_size=32000, seq_len=512, max_tokens=1_000_000_000,
    max_steps=10000, batch_size=32, precision="auto", save_every=500,
    output_dir="runs/my-lm",
)
```

- `--data` takes files (.txt, .md, .jsonl, .json, .csv), folders and raw text. `--hf` takes `repo[:config][@split][#text_field]` and streams it. Always set `--max-tokens` for big Hub datasets.
- Use `--tokenizer bpe` for anything that should become a GGUF or be used outside pretrain. `byte` needs no training but makes sequences ~4x longer and can't be made into a runnable GGUF.
- The model is saved to `<out>/final`. The tokenized data is cached in `<out>`, so a rerun starts fast.

### Fine-tune a text model

```bash
pretrain finetune --model Qwen/Qwen2.5-0.5B-Instruct --data chat.jsonl \
    --method lora --epochs 2 --batch-size 4 --grad-accum 4 --max-length 1024 --merge \
    --save-every 200 --out runs/qwen-ft

pretrain finetune --model meta-llama/Llama-3.1-8B-Instruct --data data.jsonl \
    --method qlora --grad-ckpt --out runs/llama-qlora
pretrain merge-lora --base meta-llama/Llama-3.1-8B-Instruct --adapter runs/llama-qlora/final --out llama-merged
```

```python
from pretrain import finetune_text

finetune_text("Qwen/Qwen2.5-0.5B-Instruct", "chat.jsonl", method="lora", merge=True,
              epochs=2, batch_size=4, grad_accum=4, max_length=1024, output_dir="runs/qwen-ft")
```

- Data is JSONL, one record per line: `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}` (uses the model's chat template), `{"prompt", "response"}`, `{"instruction", "input", "output"}` or `{"text"}`. Hub datasets work as `hf:<repo>`. Prompts are masked from the loss.
- Start from an `-Instruct` model when the user wants a chat model.
- LoRA with `--merge` writes a standalone model to `<out>/final/merged`. QLoRA trains on a 4-bit base, so merge it afterwards with `merge-lora`, which reloads the base in half precision.
- A model trained from scratch with pretrain can be fine-tuned too: pass its `final` folder as `--model`.
- LoRA defaults: r=16, alpha=32, all linear layers, LR 2e-4. Full fine-tuning: LR 2e-5.

### Text-to-image from scratch

```bash
pretrain train-image --data images/ --preset small --steps 20000 --batch-size 64 --save-every 1000 --out runs/t2i
pretrain generate --model runs/t2i/final --prompt "a red cube on a table" --n 4
```

- Captions come from `metadata.jsonl` (`{"file_name": "a.png", "text": "..."}`), `captions.json`, `<image>.txt` beside each image, or the file name.
- Presets: `tiny` (32 px smoke test), `small` and `base` (64 px, fit one consumer GPU), `latent-small` (256 px) and `sd-like` (512 px), which download a VAE and CLIP from the Hub. Sample images are written to `<out>/samples/` during training.
- Good results need tens of thousands of captioned images. If the user has a few hundred, fine-tuning Stable Diffusion is the better fit: tell them.

### Fine-tune Stable Diffusion

```bash
pretrain finetune-image --model stable-diffusion-v1-5/stable-diffusion-v1-5 --data my_style/ \
    --method lora --resolution 512 --steps 1500 --batch-size 4 --grad-ckpt --out runs/sd-lora
```

```python
import torch
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5",
                                               torch_dtype=torch.float16).to("cuda")
pipe.load_lora_weights("runs/sd-lora/final")       # pytorch_lora_weights.safetensors
pipe("a portrait in my style").images[0].save("out.png")
```

## Long runs: stop, resume, sessions

- Always pass `--save-every N` (steps) for runs longer than a few minutes. Checkpoints are `<out>/checkpoint-<step>/`; the last 2 are kept.
- Resume with the same command plus `--resume <out>/checkpoint-<step>` (Python: `resume_from=...`). Weights, optimizer, LR schedule and step count are restored; the data order restarts from a fresh shuffle.
- For time-limited sessions (for example "train 8 hours every night"), use the lower-level `Trainer` with a callback. It is called with `(trainer, record)` after each logged step, can call `trainer.save_checkpoint()`, and can then raise an exception to stop. Set `log_every=1` so it is checked every step.

```python
import time
from pathlib import Path

from pretrain import PretrainLM, Trainer, TrainConfig, load_tokenizer, text_model_config
from pretrain.data import TokenDataset, tokenize_corpus

OUT = Path("runs/my-lm")

class Stop(Exception):
    pass

def stop_after(hours):
    end = time.time() + hours * 3600
    def cb(trainer, rec):
        if "loss" in rec and time.time() > end:
            trainer.save_checkpoint()
            raise Stop
    return cb

def latest_checkpoint():
    cks = sorted(OUT.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    return str(cks[-1]) if cks else None

tok = load_tokenizer(OUT / "tokenizer")              # e.g. saved earlier with train_bpe_tokenizer(..., save_to=...)
ds = TokenDataset(tokenize_corpus("corpus/", tok, cache=OUT / "tokens.npy"), seq_len=512)
model = PretrainLM(text_model_config(params="50M", vocab_size=len(tok), max_seq_len=512))
cfg = TrainConfig(output_dir=str(OUT), max_steps=10000, batch_size=32, log_every=1,
                  resume_from=latest_checkpoint())
try:
    Trainer(model, ds, cfg, callbacks=[stop_after(8)],
            save_fn=lambda m, p: m.save_pretrained(p, tokenizer=tok)).train()
except Stop:
    print("paused; run the same script again to continue")
```

- When the user's terminal isn't yours to keep, start long runs in the background with output to a log file (`nohup ... > train.log 2>&1 &` on Linux, `Start-Process` on Windows), and give the user the commands to watch and stop it.
- `<out>/log.jsonl` has one JSON record per logged step (loss, LR, throughput) and per evaluation.

## Exporting

| target | how |
|---|---|
| Hugging Face (`transformers`, vLLM, TGI) | `pretrain export-hf --model runs/my-lm/final --out my-lm-hf` for from-scratch text models. Fine-tuned text models are already HF folders |
| GGUF for llama.cpp / LM Studio / Ollama | export to HF first, then llama.cpp's `convert_hf_to_gguf.py <hf-folder> --outfile model-F16.gguf --outtype f16` (or `q8_0`). For Q4_K_M / Q5_K_M run `llama-quantize` on the F16 file |
| Hugging Face Hub | `huggingface-cli login`, then `pretrain push --model runs/my-lm/final --repo user/name` (private by default; add `--hf-format` so it also opens in `transformers`) |
| other weight files | `pretrain convert model.safetensors model.npz` (or `.pt`, `.safetensors`) |

GGUF pitfalls:

- `pretrain convert ... model.gguf` writes tensors and metadata only. It is **not** a model llama.cpp can run. Use the llama.cpp converter for that.
- A model trained with `--tokenizer bpe` uses the GPT-2 pre-tokenizer, whose hash llama.cpp doesn't recognise, so the converter stops with an unknown pre-tokenizer error. Fix it by making the converter's `get_vocab_base_pre` return `"gpt-2"` (patch that method on its model classes before calling its `main()`).
- A model trained with `--tokenizer byte` can't become a runnable GGUF. Use BPE when the user wants GGUF.
- Encoder-decoder models (T5, BART) don't convert to GGUF.

## Using a trained model in code

```python
import torch
from pretrain import load_model, load_tokenizer

model = load_model("runs/my-lm/final", device="cuda")   # also a Hub id in pretrain format
tok = load_tokenizer("runs/my-lm/final")
ids = torch.tensor([tok.encode("Once upon a time")], device="cuda")
out = model.generate(ids, max_new_tokens=100, temperature=0.8, top_k=50, top_p=0.95,
                     eos_token_id=tok.eos_token_id)
print(tok.decode(out[0].tolist(), skip_special_tokens=True))
```

Image models: `load_model("runs/t2i/final").generate(["a red cube"], num_inference_steps=50, seed=0)` returns PIL images.

## Rules

- Measure, don't guess: run `pretrain gpu` and `pretrain check-data` and quote their numbers to the user. Present memory and time numbers as estimates.
- Always smoke-test with a tiny model and a few steps before a long run.
- Don't start a run that needs more disk than is free. Each checkpoint takes about 12 bytes per parameter (fp32 weights + AdamW state), two are kept, plus the final model.
- Ask before downloading very large models or datasets, starting runs longer than a few hours, or uploading anything to the Hub. Hub uploads stay private unless the user says otherwise.
- Don't hard-code `cuda:0` or one GPU's memory size into scripts; use `precision="auto"` and `device="auto"` unless there is a reason not to.
- Never print or save Hugging Face tokens in scripts or logs; use `huggingface-cli login`.
- For several GPUs add `--distributed` and start with `accelerate launch --num_processes N -m pretrain.cli train-text ...`.
- `site/generator.html` in this repo is a web page that writes these scripts for given hardware and data.

## Quick reference

| task | CLI | Python |
|---|---|---|
| GPU report | `pretrain gpu [--probe] [--json]` | `pretrain.gpu_report()` |
| list presets | `pretrain presets` | `pretrain.TEXT_PRESETS`, `pretrain.IMAGE_PRESETS` |
| data check | `pretrain check-data` | `pretrain.check_corpus(...)`, `pretrain.check_data(n_tokens, "50M")` |
| text from scratch | `pretrain train-text` | `pretrain.pretrain_text(...)` |
| fine-tune text | `pretrain finetune` | `pretrain.finetune_text(...)` |
| merge LoRA | `pretrain merge-lora` | `pretrain.merge_lora(base, adapter, out)` |
| image from scratch | `pretrain train-image` | `pretrain.train_text_to_image(...)` |
| fine-tune SD | `pretrain finetune-image` | `pretrain.finetune_text_to_image(...)` |
| generate | `pretrain generate` | `load_model(...).generate(...)` |
| HF export | `pretrain export-hf` | `model.save_hf(path, tokenizer=tok)` |
| Hub upload | `pretrain push` | `pretrain.push_to_hub(folder, repo)` |
| convert / inspect | `pretrain convert`, `pretrain inspect` | `pretrain.convert(...)`, `pretrain.inspect(...)` |

Common training options (CLI flag = `TrainConfig` field): `--steps`/`max_steps`, `--epochs`, `--batch-size`, `--grad-accum`, `--lr`, `--warmup-steps`, `--schedule cosine|linear|constant`, `--precision`, `--model-dtype`, `--optimizer adamw|adamw8bit|adafactor|sgd`, `--grad-ckpt`, `--compile`, `--ema`, `--eval-every`, `--save-every`, `--resume`, `--device`, `--distributed`.
