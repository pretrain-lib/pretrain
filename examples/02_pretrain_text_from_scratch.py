"""Pretrain a small Llama-style language model on your own text, then sample from it.

Usage: python 02_pretrain_text_from_scratch.py path/to/corpus.txt
"""
import sys

import torch

from pretrain import pretrain_text

corpus = sys.argv[1] if len(sys.argv) > 1 else "corpus.txt"
model, tok = pretrain_text(
    corpus,
    preset="small",            # tiny | mini | small | base | medium | large | 1b | 3b | 7b
    tokenizer="bpe",           # train a BPE tokenizer on the corpus ("byte" needs no training)
    bpe_vocab_size=8000,
    seq_len=512,
    max_steps=3000,
    batch_size=32,
    grad_accum=1,
    lr=6e-4,
    precision="auto",          # bf16 on Ampere+, fp16 on older GPUs, fp32 on CPU
    gradient_checkpointing=False,
    compile=torch.cuda.is_available(),
    eval_every=500,
    output_dir="runs/my-lm",
)

ids = torch.tensor([tok.encode("Once upon a time", add_special_tokens=False)], device=next(model.parameters()).device)
print(tok.decode(model.generate(ids, max_new_tokens=100)[0].tolist()))

# Export to a standard Hugging Face Llama folder (then e.g. llama.cpp convert_hf_to_gguf.py)
model.save_hf("runs/my-lm-hf", tokenizer=tok)
