"""LoRA fine-tune a Hub model on prompt/response pairs (QLoRA: method="qlora", needs CUDA + bitsandbytes)."""
import json

from pretrain import finetune_text

rows = [
    {"prompt": "Translate to French: Hello\n", "response": "Bonjour"},
    {"prompt": "Translate to French: Thank you\n", "response": "Merci"},
    {"prompt": "Translate to French: Good night\n", "response": "Bonne nuit"},
] * 50
with open("tiny_sft.jsonl", "w") as f:
    f.write("\n".join(json.dumps(r) for r in rows))

model, tok = finetune_text(
    "Qwen/Qwen2.5-0.5B",       # any causal LM or seq2seq model on the Hub
    "tiny_sft.jsonl",
    method="lora",
    lora_r=16,
    max_steps=200,
    batch_size=8,
    gradient_checkpointing=True,
    merge=True,                # also writes runs/qwen-lora/final/merged
    output_dir="runs/qwen-lora",
)
