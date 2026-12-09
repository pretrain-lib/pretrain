"""Tokenizers for from-scratch training.

* :class:`ByteTokenizer` – zero-setup UTF-8 byte tokenizer (vocab 259), great for small models.
* :func:`train_bpe_tokenizer` – train a byte-level BPE tokenizer on your own text (HF ``tokenizers``).
* :func:`load_tokenizer` – ``"byte"``, a saved folder, or any Hugging Face Hub tokenizer id.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union


class ByteTokenizer:
    """UTF-8 bytes as tokens, plus ``<pad>``, ``<bos>``, ``<eos>``."""

    name = "byte"

    def __init__(self):
        self.pad_token_id = 256
        self.bos_token_id = 257
        self.eos_token_id = 258
        self.vocab_size = 259

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids = list(text.encode("utf-8"))
        if add_special_tokens:
            ids = [self.bos_token_id] + ids + [self.eos_token_id]
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        data = bytes(int(i) for i in ids if int(i) < 256)
        return data.decode("utf-8", errors="replace")

    def __call__(self, text, **kwargs):
        if isinstance(text, str):
            return {"input_ids": self.encode(text)}
        return {"input_ids": [self.encode(t) for t in text]}

    def save_pretrained(self, path: Union[str, os.PathLike]) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "pretrain_tokenizer.json").write_text(json.dumps({"type": "byte"}))


def train_bpe_tokenizer(
    texts_or_files: Union[Iterable[str], Sequence[Union[str, os.PathLike]]],
    vocab_size: int = 32000,
    min_frequency: int = 2,
    save_to: Optional[Union[str, os.PathLike]] = None,
):
    """Train a byte-level BPE tokenizer and return a ``transformers.PreTrainedTokenizerFast``.

    ``texts_or_files`` may be a list of file paths or an iterable of strings.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    special = ["<pad>", "<bos>", "<eos>", "<unk>"]
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    items = list(texts_or_files) if not isinstance(texts_or_files, str) else [texts_or_files]
    from .data import _is_path

    if items and all(_is_path(x) and Path(str(x)).is_file() for x in items):
        tok.train([str(x) for x in items], trainer)
    else:
        tok.train_from_iterator(items, trainer)
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", bos_token="<bos>", eos_token="<eos>", unk_token="<unk>"
    )
    if save_to:
        fast.save_pretrained(str(save_to))
    return fast


def load_tokenizer(name_or_path: Union[str, os.PathLike, None] = "byte", **kwargs):
    """Load ``"byte"``, a folder saved by this library / transformers, or a Hub tokenizer id."""
    if name_or_path is None or str(name_or_path) == "byte":
        return ByteTokenizer()
    p = Path(str(name_or_path))
    if not p.exists():
        from .hub import resolve_model_path

        p = resolve_model_path(name_or_path) or p
        if p.exists():
            name_or_path = p
    if p.is_dir() and (p / "pretrain_tokenizer.json").exists():
        cfg = json.loads((p / "pretrain_tokenizer.json").read_text())
        if cfg.get("type") == "byte":
            return ByteTokenizer()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(name_or_path), **kwargs)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    return tok


def tokenizer_vocab_size(tok) -> int:
    return len(tok) if hasattr(tok, "__len__") else int(tok.vocab_size)
