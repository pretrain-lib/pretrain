<div align="center">
  <img id="logo" src="docs/logo.png" width="200px">
  <br>
  <span>Build, pretrain and fine-tune AI models, convert weights between formats, and find out what your GPU can train, all from one library.</span>
  <hr>
  <br><br>
</div>

`pretrain` is a PyTorch toolkit on top of 🤗 `transformers`, `diffusers`, `peft`, `accelerate` and `huggingface_hub`:

- **Text-to-text models from scratch**: a modern Llama-style transformer (RMSNorm, RoPE, SwiGLU, grouped-query attention, Flash/SDPA attention, KV cache) with presets from 5M to 7B parameters. It exports to a standard Hugging Face `LlamaForCausalLM`.
- **Text-to-image models from scratch**: a conditional UNet diffusion model in pixel space (fits a single consumer GPU) or latent space (with a pretrained VAE and CLIP), with classifier-free guidance and Min-SNR loss weighting.
- **Fine-tuning**: full, **LoRA** and **QLoRA** for any causal LM or seq2seq (T5/BART) model on the Hub, and LoRA or full fine-tuning for Stable-Diffusion-style models.
- **Weight formats**: load, save, inspect and convert `.pt/.pth/.bin`, `.npz`, `.safetensors` (including sharded HF folders) and `.gguf` (F32/F16/BF16/Q8_0/Q4_0/Q5_x…).
- **GPU test**: measures TFLOPS (fp32/tf32/fp16/bf16) and memory bandwidth, optionally runs real training steps on growing models, and tells you which model sizes you can fully train, LoRA, QLoRA, or only run.
- **Fast by default**: bf16/fp16 autocast with loss scaling, TF32, fused AdamW, 8-bit AdamW, Adafactor, gradient accumulation, gradient checkpointing, `torch.compile`, EMA, and multi-GPU through Accelerate. Every training run shows a **tqdm** progress bar with loss, LR, tokens/s and memory.

## Install

```bash
pip install pretrain                 # core
pip install "pretrain[all]"          # + datasets, bitsandbytes (QLoRA / 8-bit Adam)
```

Install the PyTorch build that matches your GPU first if you need a specific CUDA/ROCm version (see pytorch.org).

## 1. Test your GPU

```bash
pretrain gpu            # benchmark + "what can I train?" table
pretrain gpu --probe    # also run real training steps until memory runs out
pretrain gpu --json     # machine-readable
```

```python
import pretrain
report = pretrain.gpu_report()
report.can_train("7-8B")     # -> "qlora"
report.can_train(1.5e9)      # -> "lora" / "full" ...
```

Example output (abridged):

```
 pretrain GPU test  |  NVIDIA GeForce RTX 4090  [cuda]
 memory      : 23.99 GB total, 23.5 GB free
 matmul      : fp32 52.1 TFLOPS   tf32 82.3 TFLOPS   fp16 165.2 TFLOPS   bf16 166.0 TFLOPS
 model                               best option          full GB  LoRA GB  est tok/s
 text 1B                             full train              20.9      4.5  ...
 text 7-8B                           QLoRA (4-bit)          130.0     18.9  ...
```

Numbers like these are estimates; `--probe` checks them with real training steps.

## 2. Pretrain a text model from scratch

```bash
pretrain train-text --data corpus/ --preset small --tokenizer bpe --seq-len 512 \
    --steps 5000 --batch-size 32 --precision bf16 --compile --out runs/my-lm
pretrain generate --model runs/my-lm/final --prompt "Once upon a time"
pretrain export-hf --model runs/my-lm/final --out my-lm-hf     # standard Llama folder
```

```python
from pretrain import pretrain_text
model, tok = pretrain_text("corpus.txt", preset="small", tokenizer="byte",
                           max_steps=2000, batch_size=32, precision="auto",
                           gradient_checkpointing=True, output_dir="runs/my-lm")
```

Presets: `tiny`, `mini`, `small`, `base`, `medium`, `large`, `1b`, `3b`, `7b` (run `pretrain presets`). Data can be `.txt`, `.md`, `.jsonl` (`text` field), folders, raw strings, or `hf:<dataset>` (with the `datasets` extra).

Lower-level API:

```python
from pretrain.models import PretrainLM, text_config
from pretrain.training import Trainer, TrainConfig
from pretrain.data import TokenDataset, tokenize_corpus
from pretrain.tokenizers import ByteTokenizer

tok = ByteTokenizer()
ds = TokenDataset(tokenize_corpus("corpus.txt", tok), seq_len=256)
model = PretrainLM(text_config("mini", vocab_size=tok.vocab_size))
Trainer(model, ds, TrainConfig(max_steps=1000, batch_size=32, output_dir="runs/x")).train()
```

## 3. Fine-tune a text model (LoRA / QLoRA / full)

```bash
pretrain finetune --model Qwen/Qwen2.5-0.5B --data chat.jsonl --method lora --steps 500 --out runs/qwen-lora
pretrain finetune --model meta-llama/Llama-3.1-8B --data data.jsonl --method qlora --grad-ckpt --out runs/llama-qlora
pretrain merge-lora --base Qwen/Qwen2.5-0.5B --adapter runs/qwen-lora/final --out qwen-merged
```

Accepted record shapes: `{"prompt","response"}`, `{"instruction","input","output"}`, `{"messages":[{"role","content"}…]}` (uses the model's chat template) and `{"text"}`. Prompt tokens are masked from the loss. Encoder-decoder models (T5, BART) are detected automatically and trained as text-to-text.

## 4. Text-to-image

Train from scratch on a folder of images. Captions come from `metadata.jsonl` (`file_name`, `text`), `captions.json`, `<image>.txt`, or the file name.

```bash
pretrain train-image --data images/ --preset small --steps 20000 --batch-size 64 --out runs/t2i
pretrain generate --model runs/t2i/final --prompt "a red cube on a table" --n 4
```

Fine-tune Stable Diffusion with LoRA (saves `pytorch_lora_weights.safetensors` for `pipe.load_lora_weights`):

```bash
pretrain finetune-image --model stable-diffusion-v1-5/stable-diffusion-v1-5 --data my_style/ \
    --method lora --steps 1500 --batch-size 4 --grad-ckpt --out runs/sd-lora
```

Image presets: `tiny`, `small`, `base` (pixel space, native text encoder) and `latent-small`, `sd-like` (pretrained VAE + CLIP from the Hub).

## 5. Weight formats

```bash
pretrain inspect model.safetensors
pretrain convert model.safetensors model.gguf --quant q8_0
pretrain convert model.gguf model.npz
pretrain convert pytorch_model.bin model.safetensors --dtype bf16
pretrain convert some-hf-model-folder/ model.pt
```

```python
from pretrain.formats import load_state_dict, save_state_dict, convert, inspect
sd = load_state_dict("model.gguf")                # dict[str, torch.Tensor], dequantized
save_state_dict(sd, "model.npz")                 # bf16 survives the trip
convert("model.pt", "model.gguf", quant="q4_0")
```

Notes: `.pt` files are loaded with `weights_only=True` for safety. GGUF quantization keeps 1-D tensors (norms, biases) in F32. GGUF files written here hold tensors and metadata. To make a GGUF that llama.cpp can *run*, export with `pretrain export-hf` and use llama.cpp's `convert_hf_to_gguf.py`, which also embeds the tokenizer.

## Performance options

| option | CLI | what it does |
|---|---|---|
| `precision="auto"/"bf16"/"fp16"` | `--precision` | autocast mixed precision (+ loss scaling for fp16) |
| `model_dtype="bf16"` | `--model-dtype` | keep weights in bf16 (half the memory) |
| `gradient_checkpointing=True` | `--grad-ckpt` | trade ~30% speed for much less activation memory |
| `compile=True` | `--compile` | `torch.compile` the model |
| `optimizer="adamw8bit"/"adafactor"` | `--optimizer` | smaller optimizer state |
| `grad_accum=8` | `--grad-accum` | larger effective batch |
| `ema_decay=0.999` | `--ema` | EMA weights (diffusion) |
| `distributed=True` | `--distributed` | multi-GPU via `accelerate launch -m pretrain.cli ...` |

TF32 matmuls and cuDNN autotuning are switched on automatically, and AdamW uses the fused CUDA kernel when it can.

## License

APACHE 2.0
