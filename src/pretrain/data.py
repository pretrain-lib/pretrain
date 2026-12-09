"""Datasets for pretraining and fine-tuning.

* :class:`TokenDataset` – packed fixed-length blocks from a token stream (pretraining).
* :func:`tokenize_corpus` – turn .txt / .md / .jsonl files, folders or HF datasets into tokens
  (with optional on-disk cache as ``.npy``).
* :class:`SFTDataset` – prompt/response or chat records with prompt tokens masked out of the loss.
* :class:`ImageCaptionDataset` – a folder of images with captions for text-to-image training.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Union

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

PathLike = Union[str, os.PathLike]
TEXT_EXTS = {".txt", ".md", ".text", ".rst", ".py", ".jsonl", ".json", ".csv", ".tsv"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}


# --------------------------------------------------------------------------------------
# Reading raw records
# --------------------------------------------------------------------------------------
def _is_path(x) -> bool:
    """True if ``x`` names an existing file or folder (safe for long raw strings)."""
    if not isinstance(x, (str, os.PathLike)):
        return False
    s = str(x)
    if "\n" in s or len(s) > 4096:
        return False
    try:
        return Path(s).exists()
    except (OSError, ValueError):
        return False


def _expand(sources: Union[PathLike, Sequence[PathLike]], exts=TEXT_EXTS) -> List[Path]:
    if isinstance(sources, (str, os.PathLike)):
        sources = [sources]
    files: List[Path] = []
    for s in sources:
        p = Path(s)
        if p.is_dir():
            files.extend(sorted(f for f in p.rglob("*") if f.suffix.lower() in exts and f.is_file()))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(s)
    return files


def read_records(path: PathLike) -> List[Dict[str, Any]]:
    """Read ``.jsonl``, ``.json`` (list), ``.csv``/``.tsv`` or plain text (one record per file)."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".jsonl":
        with open(p, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if suf == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else data.get("data", [data])
    if suf in (".csv", ".tsv"):
        with open(p, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t" if suf == ".tsv" else ","))
    return [{"text": p.read_text(encoding="utf-8", errors="replace")}]


def parse_hf_spec(spec: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Parse a Hugging Face dataset reference.

    Strings look like ``"hf:<repo>[:<config>][@<split>][#<text_field>]"``, e.g.
    ``"hf:roneneldan/TinyStories"``, ``"hf:wikimedia/wikipedia:20231101.ro@train#text"``.
    Dicts may hold ``dataset``, ``config``, ``split``, ``text_field``, ``max_docs``,
    ``streaming``, ``data_files``, ``revision``.
    """
    if isinstance(spec, dict):
        d = dict(spec)
        d.setdefault("config", d.pop("name", None))
        return d
    s = spec[3:] if spec.startswith("hf:") else spec
    out: Dict[str, Any] = {}
    if "#" in s:
        s, out["text_field"] = s.split("#", 1)
    if "@" in s:
        s, out["split"] = s.split("@", 1)
    parts = s.split(":", 1)
    out["dataset"] = parts[0]
    out["config"] = parts[1] if len(parts) > 1 and parts[1] else None
    return out


def _is_hf(x) -> bool:
    return (isinstance(x, str) and x.startswith("hf:")) or (isinstance(x, dict) and "dataset" in x)


def iter_hf_records(spec, split: str = "train", streaming: Optional[bool] = None) -> Iterator[Dict[str, Any]]:
    """Yield records from a Hugging Face Hub dataset (streamed by default, so nothing huge is downloaded)."""
    try:
        from datasets import load_dataset
    except ImportError as e:  # pragma: no cover
        raise ImportError("Hugging Face datasets need the 'datasets' package: pip install datasets") from e
    d = parse_hf_spec(spec)
    stream = d.get("streaming", True if streaming is None else streaming)
    kw = {k: d[k] for k in ("data_files", "revision") if d.get(k)}
    ds = load_dataset(d["dataset"], d.get("config"), split=d.get("split") or split, streaming=stream, **kw)
    max_docs = d.get("max_docs")
    for i, rec in enumerate(ds):
        if max_docs is not None and i >= max_docs:
            break
        yield dict(rec)


def iter_records(source, split: str = "train", streaming: Optional[bool] = None) -> Iterator[Dict[str, Any]]:
    """Yield records from files/folders, HF datasets, record dicts, or a list mixing all of them."""
    if isinstance(source, dict) and not _is_hf(source):
        yield source
    elif _is_hf(source):
        yield from iter_hf_records(source, split=split, streaming=streaming)
    elif isinstance(source, (list, tuple)):
        for item in source:
            yield from iter_records(item, split=split, streaming=streaming)
    elif _is_path(source):
        for f in _expand(source):
            yield from read_records(f)
    elif isinstance(source, str):
        yield {"text": source}  # a raw string
    else:
        raise FileNotFoundError(str(source))


def load_records(source, split: str = "train", text_field: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load all records into memory (see :func:`iter_records` for the accepted sources)."""
    return list(iter_records(source, split=split, streaming=False))


def iter_documents(source, text_field: Optional[str] = None, split: str = "train",
                   streaming: Optional[bool] = None) -> Iterator[str]:
    """Yield plain-text documents from any mix of sources.

    ``source`` can be a path, a folder, a raw string, ``"hf:<dataset>..."``, a dict spec, or a list
    mixing those, e.g. ``["corpus/", "hf:roneneldan/TinyStories", "hf:wikitext:wikitext-103-raw-v1"]``.
    """
    if isinstance(source, (list, tuple)) and not (source and isinstance(source[0], dict) and not _is_hf(source[0])):
        for item in source:
            yield from iter_documents(item, text_field, split, streaming)
        return
    field = parse_hf_spec(source).get("text_field") if _is_hf(source) else None
    for rec in iter_records(source, split=split, streaming=streaming):
        txt = record_text(rec, field or text_field)
        if txt:
            yield txt


def source_fingerprint(source, *extra) -> str:
    """Short hash of a data source description (used to name token caches)."""
    import hashlib

    def norm(x):
        if isinstance(x, (list, tuple)):
            return [norm(i) for i in x]
        if isinstance(x, dict):
            return {k: norm(v) for k, v in sorted(x.items())}
        if _is_path(x):
            p = Path(str(x))
            files = _expand(p) if p.is_dir() else [p]
            return [str(p.resolve())] + [(str(f), f.stat().st_size, int(f.stat().st_mtime)) for f in files[:10000]]
        s = str(x)
        return s if len(s) < 256 else hashlib.sha1(s.encode()).hexdigest()

    blob = json.dumps([norm(source), [str(e) for e in extra]], default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def record_text(rec: Dict[str, Any], text_field: Optional[str] = None) -> str:
    if text_field:
        return str(rec[text_field])
    for k in ("text", "content", "body", "document"):
        if k in rec:
            return str(rec[k])
    if "prompt" in rec and ("response" in rec or "completion" in rec):
        return str(rec["prompt"]) + str(rec.get("response", rec.get("completion")))
    return " ".join(str(v) for v in rec.values() if isinstance(v, str))


# --------------------------------------------------------------------------------------
# Pretraining: token stream + packed blocks
# --------------------------------------------------------------------------------------
def _encode(tokenizer, text: str) -> List[int]:
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(text))


def tokenize_corpus(source, tokenizer, cache: Optional[PathLike] = None, append_eos: bool = True,
                    text_field: Optional[str] = None, split: str = "train",
                    max_tokens: Optional[int] = None, streaming: Optional[bool] = None) -> np.ndarray:
    """Tokenize every document in ``source`` into one flat ``np.ndarray`` of token ids.

    ``source`` is anything :func:`iter_documents` accepts, including a list of Hugging Face
    datasets. ``max_tokens`` stops early (handy with huge streamed datasets).
    If ``cache`` is given and exists, it is loaded instead (``.npy``); otherwise it is written.
    """
    if cache is not None and Path(cache).exists():
        return np.load(cache, mmap_mode="r")
    eos = getattr(tokenizer, "eos_token_id", None)
    chunks: List[np.ndarray] = []
    vocab = len(tokenizer) if hasattr(tokenizer, "__len__") else tokenizer.vocab_size
    dtype = np.uint16 if vocab < 65535 else np.uint32
    total = 0
    bar = tqdm(desc="tokenizing", unit="tok", unit_scale=True, total=max_tokens, leave=False)
    for d in iter_documents(source, text_field=text_field, split=split, streaming=streaming):
        ids = _encode(tokenizer, d)
        if append_eos and eos is not None:
            ids.append(eos)
        if max_tokens is not None and total + len(ids) > max_tokens:
            ids = ids[: max_tokens - total]
        chunks.append(np.asarray(ids, dtype=dtype))
        total += len(ids)
        bar.update(len(ids))
        if max_tokens is not None and total >= max_tokens:
            break
    bar.close()
    arr = np.concatenate(chunks) if chunks else np.zeros(0, dtype=dtype)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, arr)
    return arr


class TokenDataset(Dataset):
    """Non-overlapping blocks of ``seq_len`` tokens; ``input_ids == labels`` (the model shifts)."""

    def __init__(self, tokens: Union[np.ndarray, torch.Tensor, Sequence[int]], seq_len: int):
        self.tokens = np.asarray(tokens)
        self.seq_len = seq_len
        if len(self.tokens) < seq_len + 1:
            raise ValueError(f"Need at least {seq_len + 1} tokens, got {len(self.tokens)}. "
                             "Use more data or a smaller seq_len.")
        self.n = (len(self.tokens) - 1) // seq_len

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        s = i * self.seq_len
        block = torch.from_numpy(self.tokens[s: s + self.seq_len].astype(np.int64))
        return {"input_ids": block, "labels": block}

    @classmethod
    def from_source(cls, source, tokenizer, seq_len: int, cache: Optional[PathLike] = None, **kw):
        return cls(tokenize_corpus(source, tokenizer, cache=cache, **kw), seq_len)

    def split(self, val_fraction: float = 0.01, seed: int = 0):
        """Return (train, val) subsets."""
        from torch.utils.data import Subset

        idx = np.random.default_rng(seed).permutation(len(self))
        n_val = max(1, int(len(self) * val_fraction)) if len(self) > 1 else 0
        return Subset(self, idx[n_val:].tolist()), Subset(self, idx[:n_val].tolist())


# --------------------------------------------------------------------------------------
# Fine-tuning: supervised (prompt -> response) records
# --------------------------------------------------------------------------------------
def _split_record(rec: Dict[str, Any]):
    """Return (prompt, response) or (None, text) for plain-text records."""
    if "messages" in rec or "conversations" in rec:
        return "__chat__", rec.get("messages") or rec.get("conversations")
    if "instruction" in rec:
        inp = rec.get("input") or ""
        prompt = f"### Instruction:\n{rec['instruction']}\n" + (f"\n### Input:\n{inp}\n" if inp else "") \
            + "\n### Response:\n"
        return prompt, str(rec.get("output", rec.get("response", "")))
    for pk, rk in (("prompt", "response"), ("prompt", "completion"), ("input", "output"),
                   ("question", "answer"), ("source", "target")):
        if pk in rec and rk in rec:
            return str(rec[pk]), str(rec[rk])
    return None, record_text(rec)


def _chat_ids(tokenizer, msgs, add_generation_prompt: bool) -> List[int]:
    out = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=add_generation_prompt)
    if hasattr(out, "keys") and "input_ids" in out:
        out = out["input_ids"]
    return list(out)


class SFTDataset(Dataset):
    """Supervised fine-tuning records for causal LMs.

    Accepts records shaped like ``{"prompt", "response"}``, ``{"instruction", "input", "output"}``,
    ``{"messages": [{"role", "content"}...]}`` (uses the tokenizer's chat template) or ``{"text"}``.
    Prompt tokens get label ``-100`` so only the answer is learned (``train_on_prompt=False``).
    """

    def __init__(self, records: Sequence[Dict[str, Any]], tokenizer, max_length: int = 1024,
                 train_on_prompt: bool = False):
        self.items: List[Dict[str, List[int]]] = []
        eos = getattr(tokenizer, "eos_token_id", None)
        bos = getattr(tokenizer, "bos_token_id", None)
        for rec in tqdm(records, desc="tokenizing", leave=False):
            prompt, resp = _split_record(rec)
            if prompt == "__chat__":
                msgs = resp
                full = _chat_ids(tokenizer, msgs, False)
                head = _chat_ids(tokenizer, msgs[:-1], True) if len(msgs) > 1 else []
                p_ids, r_ids = full[: len(head)], full[len(head):]
            elif prompt is None:
                p_ids, r_ids = [], _encode(tokenizer, resp)
            else:
                p_ids, r_ids = _encode(tokenizer, prompt), _encode(tokenizer, resp)
            if bos is not None and prompt != "__chat__":
                p_ids = [bos] + p_ids
            if eos is not None and prompt != "__chat__":
                r_ids = r_ids + [eos]
            ids = (p_ids + r_ids)[:max_length]
            labels = ([-100] * len(p_ids) if not train_on_prompt else list(p_ids)) + list(r_ids)
            labels = labels[:max_length]
            if all(l == -100 for l in labels):
                continue
            self.items.append({"input_ids": ids, "labels": labels})

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class Seq2SeqDataset(Dataset):
    """Source/target pairs for encoder-decoder models (T5, BART...)."""

    def __init__(self, records, tokenizer, max_source_length: int = 512, max_target_length: int = 256):
        self.items = []
        for rec in tqdm(records, desc="tokenizing", leave=False):
            src, tgt = _split_record(rec)
            if src is None or src == "__chat__":
                continue
            s = tokenizer(src, truncation=True, max_length=max_source_length)["input_ids"]
            t = tokenizer(text_target=tgt, truncation=True, max_length=max_target_length)["input_ids"]
            self.items.append({"input_ids": s, "labels": t})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class PadCollator:
    """Right-pads ``input_ids`` / ``labels`` and builds ``attention_mask``."""

    def __init__(self, pad_token_id: int = 0, pad_to_multiple_of: Optional[int] = 8):
        self.pad = pad_token_id
        self.mult = pad_to_multiple_of

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        def pad(seqs, value):
            n = max(len(s) for s in seqs)
            if self.mult:
                n = ((n + self.mult - 1) // self.mult) * self.mult
            out = torch.full((len(seqs), n), value, dtype=torch.long)
            for i, s in enumerate(seqs):
                out[i, : len(s)] = torch.as_tensor(s, dtype=torch.long)
            return out

        ids = [b["input_ids"] for b in batch]
        out = {"input_ids": pad(ids, self.pad),
               "attention_mask": pad([[1] * len(s) for s in ids], 0)}
        if "labels" in batch[0]:
            out["labels"] = pad([b["labels"] for b in batch], -100)
        return out


# --------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------
class ImageCaptionDataset(Dataset):
    """A folder of images with captions.

    Captions are read, in order of preference, from ``metadata.jsonl`` (``file_name`` + ``text``,
    the Hugging Face imagefolder layout), ``captions.json`` (``{file_name: caption}``), a ``.txt``
    file next to each image, or the file name itself (``red_cube.png`` -> ``"red cube"``).
    Images are resized, center-cropped, optionally flipped, and scaled to ``[-1, 1]``.
    """

    def __init__(self, folder: PathLike, resolution: int = 64, center_crop: bool = True,
                 random_flip: bool = True, caption_field: str = "text"):
        from PIL import Image  # noqa: F401  (fail early if Pillow is missing)

        self.folder = Path(folder)
        self.resolution = resolution
        self.center_crop = center_crop
        self.random_flip = random_flip
        captions: Dict[str, str] = {}
        meta = self.folder / "metadata.jsonl"
        if meta.exists():
            for rec in read_records(meta):
                captions[rec["file_name"]] = str(rec.get(caption_field, rec.get("caption", "")))
        cj = self.folder / "captions.json"
        if cj.exists():
            captions.update(json.loads(cj.read_text()))
        self.items = []
        for f in _expand(self.folder, IMAGE_EXTS):
            rel = str(f.relative_to(self.folder)).replace(os.sep, "/")
            if rel in captions:
                cap = captions[rel]
            elif f.with_suffix(".txt").exists():
                cap = f.with_suffix(".txt").read_text(encoding="utf-8").strip()
            else:
                cap = f.stem.replace("_", " ").replace("-", " ")
            self.items.append((f, cap))
        if not self.items:
            raise ValueError(f"No images found in {folder}")

    def __len__(self):
        return len(self.items)

    def load_image(self, path: Path) -> torch.Tensor:
        from PIL import Image

        img = Image.open(path).convert("RGB")
        r = self.resolution
        w, h = img.size
        scale = r / min(w, h)
        img = img.resize((max(r, round(w * scale)), max(r, round(h * scale))), Image.BICUBIC)
        w, h = img.size
        if self.center_crop:
            left, top = (w - r) // 2, (h - r) // 2
        else:
            left, top = np.random.randint(0, w - r + 1), np.random.randint(0, h - r + 1)
        img = img.crop((left, top, left + r, top + r))
        if self.random_flip and np.random.rand() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    def __getitem__(self, i):
        path, cap = self.items[i]
        return {"pixel_values": self.load_image(path), "prompts": cap}


def image_collate(batch):
    return {"pixel_values": torch.stack([b["pixel_values"] for b in batch]),
            "prompts": [b["prompts"] for b in batch]}
