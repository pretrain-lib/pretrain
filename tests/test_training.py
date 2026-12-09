import json

import numpy as np
import pytest
import torch

from pretrain.data import ImageCaptionDataset, PadCollator, SFTDataset, TokenDataset, tokenize_corpus
from pretrain.models import build_text_model
from pretrain.tokenizers import ByteTokenizer, load_tokenizer, train_bpe_tokenizer
from pretrain.training import (
    Trainer,
    TrainConfig,
    finetune_text,
    finetune_text_to_image,
    pretrain_text,
    train_text_to_image,
)

TEXT = ("the quick brown fox jumps over the lazy dog. " * 200)


def test_trainer_reduces_loss(tmp_path):
    tok = ByteTokenizer()
    ds = TokenDataset(tokenize_corpus(TEXT, tok), seq_len=32)
    model = build_text_model("tiny", vocab_size=tok.vocab_size)
    cfg = TrainConfig(output_dir=str(tmp_path), max_steps=40, batch_size=8, lr=3e-3, warmup_steps=5,
                      log_every=5, progress=False, device="cpu", save_every=20)
    hist = Trainer(model, ds, cfg).train()
    losses = [h["loss"] for h in hist if "loss" in h]
    assert losses[-1] < losses[0] * 0.7
    assert (tmp_path / "final" / "model.safetensors").exists()
    assert (tmp_path / "checkpoint-40" / "trainer_state.pt").exists()
    assert (tmp_path / "log.jsonl").exists()


def test_trainer_resume(tmp_path):
    tok = ByteTokenizer()
    ds = TokenDataset(tokenize_corpus(TEXT, tok), seq_len=32)
    cfg = dict(output_dir=str(tmp_path), batch_size=4, progress=False, device="cpu", save_every=5)
    Trainer(build_text_model("tiny", vocab_size=259), ds, TrainConfig(max_steps=5, **cfg)).train()
    t = Trainer(build_text_model("tiny", vocab_size=259), ds,
                TrainConfig(max_steps=8, resume_from=str(tmp_path / "checkpoint-5"), **cfg))
    t.train()
    assert t.step == 8


def test_grad_accum_and_ema(tmp_path):
    tok = ByteTokenizer()
    ds = TokenDataset(tokenize_corpus(TEXT, tok), seq_len=16)
    model = build_text_model("tiny", vocab_size=259)
    cfg = TrainConfig(output_dir=str(tmp_path), max_steps=3, batch_size=2, grad_accum=2, ema_decay=0.9,
                      gradient_checkpointing=True, progress=False, device="cpu", optimizer="adamw")
    Trainer(model, ds, cfg).train()


def test_pretrain_text_recipe(tmp_path):
    (tmp_path / "corpus.txt").write_text(TEXT)
    model, tok = pretrain_text(str(tmp_path / "corpus.txt"), preset="tiny", tokenizer="byte",
                               output_dir=str(tmp_path / "run"), seq_len=32, max_steps=5,
                               batch_size=4, device="cpu", progress=False)
    assert (tmp_path / "run" / "final" / "config.json").exists()
    from pretrain.models import load_model

    loaded = load_model(tmp_path / "run" / "final")
    assert loaded.config.vocab_size == 259
    assert isinstance(load_tokenizer(tmp_path / "run" / "final"), ByteTokenizer)


def test_bpe_tokenizer(tmp_path):
    tok = train_bpe_tokenizer([TEXT, "hello world"], vocab_size=300, save_to=tmp_path / "tok")
    ids = tok.encode("the quick brown fox", add_special_tokens=False)
    assert tok.decode(ids) == "the quick brown fox"
    assert load_tokenizer(tmp_path / "tok").encode("fox", add_special_tokens=False) == \
        tok.encode("fox", add_special_tokens=False)


def test_sft_dataset_masks_prompt():
    tok = ByteTokenizer()
    ds = SFTDataset([{"prompt": "Q: hi\nA:", "response": " hello"}], tok)
    item = ds[0]
    n_prompt = 1 + len("Q: hi\nA:")  # bos + prompt
    assert all(l == -100 for l in item["labels"][:n_prompt])
    assert item["labels"][n_prompt:] == item["input_ids"][n_prompt:]
    batch = PadCollator(tok.pad_token_id)([item, item])
    assert batch["input_ids"].shape[1] % 8 == 0


def _tiny_hf_gpt2(tmp_path):
    from transformers import GPT2Config, GPT2LMHeadModel

    cfg = GPT2Config(vocab_size=259, n_positions=128, n_embd=32, n_layer=2, n_head=2)
    return GPT2LMHeadModel(cfg)


@pytest.mark.parametrize("method", ["lora", "full"])
def test_finetune_text(tmp_path, method):
    model = _tiny_hf_gpt2(tmp_path)
    data = [{"prompt": f"Q{i}:", "response": f" answer {i}"} for i in range(16)]
    tm = ["c_attn"] if method == "lora" else "all-linear"
    ft, tok = finetune_text(model, data, method=method, tokenizer=ByteTokenizer(),
                            output_dir=str(tmp_path / method), target_modules=tm, max_steps=3,
                            batch_size=4, device="cpu", progress=False, merge=True)
    final = tmp_path / method / "final"
    if method == "lora":
        assert (final / "adapter_config.json").exists()
        assert (final / "merged" / "config.json").exists()
    else:
        assert (final / "config.json").exists()


def _make_images(folder, n=4, size=40):
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    meta = []
    for i in range(n):
        arr = (np.random.rand(size, size + 8, 3) * 255).astype("uint8")
        Image.fromarray(arr).save(folder / f"img_{i}.png")
        meta.append({"file_name": f"img_{i}.png", "text": f"noise number {i}"})
    (folder / "metadata.jsonl").write_text("\n".join(json.dumps(m) for m in meta))


def test_image_dataset(tmp_path):
    _make_images(tmp_path / "imgs")
    ds = ImageCaptionDataset(tmp_path / "imgs", resolution=32)
    item = ds[0]
    assert item["pixel_values"].shape == (3, 32, 32)
    assert item["prompts"].startswith("noise number")
    assert -1.0 <= float(item["pixel_values"].min()) and float(item["pixel_values"].max()) <= 1.0


def test_train_and_finetune_image(tmp_path):
    _make_images(tmp_path / "imgs")
    model = train_text_to_image(str(tmp_path / "imgs"), preset="tiny", output_dir=str(tmp_path / "t2i"),
                                max_steps=2, batch_size=2, device="cpu", progress=False)
    assert (tmp_path / "t2i" / "final" / "pretrain_config.json").exists()
    ft = finetune_text_to_image(str(tmp_path / "t2i" / "final"), str(tmp_path / "imgs"), method="lora",
                                output_dir=str(tmp_path / "lora"), max_steps=2, batch_size=2, lora_r=4,
                                device="cpu", progress=False)
    assert (tmp_path / "lora" / "final" / "pytorch_lora_weights.safetensors").exists()
