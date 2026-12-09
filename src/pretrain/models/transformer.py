"""A from-scratch decoder-only transformer language model (text-to-text).

Modern, fast architecture: RMSNorm, rotary embeddings, SwiGLU MLP, grouped-query attention,
``scaled_dot_product_attention`` (Flash / memory-efficient kernels when available),
optional gradient checkpointing and a KV cache for generation.

The weight layout matches Hugging Face's Llama exactly, so :meth:`PretrainLM.to_hf` gives you a
``LlamaForCausalLM`` that works with ``transformers``, ``peft``, vLLM, and llama.cpp's
``convert_hf_to_gguf.py``.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class TransformerConfig:
    vocab_size: int = 32000
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: Optional[int] = None
    hidden_dim: Optional[int] = None  # MLP width; default ~ 8/3 * dim rounded to multiple_of
    multiple_of: int = 64
    max_seq_len: int = 2048
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    dropout: float = 0.0
    tie_embeddings: bool = True
    init_std: float = 0.02

    def __post_init__(self):
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.hidden_dim is None:
            h = int(2 * (4 * self.dim) / 3)
            self.hidden_dim = self.multiple_of * ((h + self.multiple_of - 1) // self.multiple_of)
        if self.dim % self.n_heads:
            raise ValueError("dim must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    def num_params(self) -> int:
        """Exact parameter count for this config."""
        kv = self.n_kv_heads * self.head_dim
        attn = self.dim * self.dim * 2 + self.dim * kv * 2
        mlp = 3 * self.dim * self.hidden_dim
        per_layer = attn + mlp + 2 * self.dim
        emb = self.vocab_size * self.dim
        head = 0 if self.tie_embeddings else emb
        return emb + head + self.n_layers * per_layer + self.dim

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TransformerConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


# Ready-made sizes. Parameter counts assume a 32k vocabulary.
TEXT_PRESETS: Dict[str, dict] = {
    "tiny":   dict(dim=128,  n_layers=4,  n_heads=4,  max_seq_len=512),                    # ~5M
    "mini":   dict(dim=256,  n_layers=6,  n_heads=8,  max_seq_len=1024),                   # ~13M
    "small":  dict(dim=512,  n_layers=8,  n_heads=8,  max_seq_len=1024),                   # ~42M
    "base":   dict(dim=768,  n_layers=12, n_heads=12, max_seq_len=2048),                   # ~110M
    "medium": dict(dim=1024, n_layers=24, n_heads=16, n_kv_heads=8, max_seq_len=2048),     # ~320M
    "large":  dict(dim=1536, n_layers=24, n_heads=16, n_kv_heads=8, max_seq_len=2048),     # ~700M
    "1b":     dict(dim=2048, n_layers=16, n_heads=32, n_kv_heads=8, hidden_dim=8192, max_seq_len=4096),
    "3b":     dict(dim=3072, n_layers=28, n_heads=24, n_kv_heads=8, hidden_dim=8192, max_seq_len=4096),
    "7b":     dict(dim=4096, n_layers=32, n_heads=32, n_kv_heads=8, hidden_dim=14336, max_seq_len=4096),
}


def text_config(preset: str = "small", **overrides) -> TransformerConfig:
    if preset not in TEXT_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {list(TEXT_PRESETS)}")
    cfg = dict(TEXT_PRESETS[preset])
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return TransformerConfig(**cfg)


# --------------------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def _rope_cache(seq_len: int, head_dim: int, theta: float, device, dtype=torch.float32):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    return x * cos + _rotate_half(x) * sin


class Attention(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv = cfg.n_kv_heads
        self.hd = cfg.head_dim
        self.q_proj = nn.Linear(cfg.dim, cfg.n_heads * self.hd, bias=False)
        self.k_proj = nn.Linear(cfg.dim, self.n_kv * self.hd, bias=False)
        self.v_proj = nn.Linear(cfg.dim, self.n_kv * self.hd, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.hd, cfg.dim, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, kv_cache=None, attn_mask=None):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv, self.hd).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if kv_cache is not None:
            pk, pv = kv_cache
            if pk is not None:
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
        new_cache = (k, v)
        if self.n_kv != self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        is_causal = attn_mask is None and t > 1
        if attn_mask is None and t > 1 and k.shape[2] != t:
            # chunked prefill with a cache: build an explicit causal mask
            offset = k.shape[2] - t
            attn_mask = torch.ones(t, k.shape[2], dtype=torch.bool, device=x.device).tril(offset)
            is_causal = False
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).reshape(b, t, -1)
        return self.o_proj(y), new_cache


class MLP(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.down_proj = nn.Linear(cfg.hidden_dim, cfg.dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.mlp = MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, kv_cache=None, attn_mask=None):
        h, cache = self.self_attn(self.input_layernorm(x), cos, sin, kv_cache, attn_mask)
        x = x + self.drop(h)
        x = x + self.drop(self.mlp(self.post_attention_layernorm(x)))
        return x, cache


class PretrainLM(nn.Module):
    """Decoder-only causal language model.

    >>> from pretrain.models import PretrainLM, text_config
    >>> model = PretrainLM(text_config("small", vocab_size=259))
    >>> out = model(input_ids, labels=input_ids)   # out["loss"], out["logits"]
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.dim, config.norm_eps)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.gradient_checkpointing = False
        self._rope = None
        self.apply(self._init_weights)
        # scaled init for residual projections (GPT-2 style)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=config.init_std / math.sqrt(2 * config.n_layers))

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=self.config.init_std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=self.config.init_std)

    # -- utilities -------------------------------------------------------------------
    def gradient_checkpointing_enable(self, **_):
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.gradient_checkpointing = False

    def num_parameters(self, trainable_only: bool = False) -> int:
        seen, total = set(), 0
        for p in self.parameters():
            if id(p) in seen or (trainable_only and not p.requires_grad):
                continue
            seen.add(id(p))
            total += p.numel()
        return total

    def _rope_for(self, start: int, length: int, device, dtype):
        need = start + length
        if self._rope is None or self._rope[0].shape[0] < need or self._rope[0].device != device:
            n = max(need, self.config.max_seq_len)
            self._rope = _rope_cache(n, self.config.head_dim, self.config.rope_theta, device)
        cos, sin = self._rope
        return cos[start:need].to(dtype), sin[start:need].to(dtype)

    # -- forward ---------------------------------------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        **_,
    ) -> Dict[str, torch.Tensor]:
        b, t = input_ids.shape
        start = 0
        if past_key_values is not None and past_key_values[0][0] is not None:
            start = past_key_values[0][0].shape[2]
        x = self.embed_tokens(input_ids)
        cos, sin = self._rope_for(start, t, x.device, x.dtype)
        mask = None
        if attention_mask is not None and not bool(attention_mask.all()):
            # padding mask (b, t) -> (b, 1, t, t) causal & key-padding
            causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
            mask = causal[None, None] & attention_mask[:, None, None, :].bool()
            mask = mask | torch.eye(t, dtype=torch.bool, device=x.device)[None, None]  # no empty rows
        caches = []
        for i, layer in enumerate(self.layers):
            pkv = past_key_values[i] if past_key_values is not None else None
            if self.gradient_checkpointing and self.training:
                x, c = checkpoint(layer, x, cos, sin, pkv, mask, use_reentrant=False)
            else:
                x, c = layer(x, cos, sin, pkv, mask)
            if use_cache:
                caches.append(c)
        x = self.norm(x)
        out: Dict[str, torch.Tensor] = {}
        if labels is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            out["loss"] = loss
            out["logits"] = logits
        else:
            out["logits"] = self.lm_head(x[:, -1:] if use_cache else x)
        if use_cache:
            out["past_key_values"] = caches
        return out

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: Optional[int] = 50,
        top_p: Optional[float] = 0.95,
        eos_token_id: Optional[int] = None,
        repetition_penalty: float = 1.0,
    ) -> torch.Tensor:
        """Sample a continuation (uses a KV cache)."""
        was_training = self.training
        self.eval()
        ids = input_ids
        cache = [(None, None)] * len(self.layers)
        out = self(ids[:, -self.config.max_seq_len:], past_key_values=cache, use_cache=True)
        for _ in range(max_new_tokens):
            logits = out["logits"][:, -1, :].float()
            if repetition_penalty != 1.0:
                prev = torch.gather(logits, 1, ids)
                prev = torch.where(prev > 0, prev / repetition_penalty, prev * repetition_penalty)
                logits.scatter_(1, ids, prev)
            if temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                if top_p and top_p < 1.0:
                    sl, si = torch.sort(logits, descending=True)
                    cp = sl.softmax(-1).cumsum(-1)
                    remove = cp - sl.softmax(-1) > top_p
                    sl[remove] = -float("inf")
                    logits = torch.full_like(logits, -float("inf")).scatter(1, si, sl)
                nxt = torch.multinomial(logits.softmax(-1), 1)
            ids = torch.cat([ids, nxt], dim=1)
            if eos_token_id is not None and bool((nxt == eos_token_id).all()):
                break
            if out["past_key_values"][0][0].shape[2] >= self.config.max_seq_len:
                cache = [(None, None)] * len(self.layers)
                out = self(ids[:, -self.config.max_seq_len:], past_key_values=cache, use_cache=True)
            else:
                out = self(nxt, past_key_values=out["past_key_values"], use_cache=True)
        if was_training:
            self.train()
        return ids

    # -- persistence -----------------------------------------------------------------
    def save_pretrained(self, path: Union[str, os.PathLike], dtype=None, tokenizer=None) -> Path:
        """Write ``config.json`` + ``model.safetensors`` (and the tokenizer if given)."""
        from ..formats import save_state_dict

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(json.dumps(
            {"pretrain_model_type": "text", **self.config.to_dict()}, indent=2))
        sd = {k: v for k, v in self.state_dict().items()
              if not (self.config.tie_embeddings and k == "lm_head.weight")}
        save_state_dict(sd, path / "model.safetensors", dtype=dtype, metadata={"format": "pt"})
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(path))
        return path

    @classmethod
    def from_pretrained(cls, path: Union[str, os.PathLike], device="cpu", dtype=None) -> "PretrainLM":
        from ..formats import load_state_dict
        from ..hub import resolve_model_path

        path = resolve_model_path(path) or Path(path)
        cfg = TransformerConfig.from_dict(json.loads((path / "config.json").read_text()))
        model = cls(cfg)
        sd = load_state_dict(path / "model.safetensors")
        missing, unexpected = model.load_state_dict(sd, strict=False)
        missing = [m for m in missing if not (cfg.tie_embeddings and m == "lm_head.weight")]
        if missing or unexpected:
            raise RuntimeError(f"Weight mismatch. missing={missing} unexpected={unexpected}")
        if dtype is not None:
            from ..utils import to_dtype
            model = model.to(to_dtype(dtype))
        return model.to(device)

    # -- Hugging Face interop -------------------------------------------------------
    def hf_config(self):
        from transformers import LlamaConfig

        c = self.config
        return LlamaConfig(
            vocab_size=c.vocab_size, hidden_size=c.dim, intermediate_size=c.hidden_dim,
            num_hidden_layers=c.n_layers, num_attention_heads=c.n_heads,
            num_key_value_heads=c.n_kv_heads, max_position_embeddings=c.max_seq_len,
            rms_norm_eps=c.norm_eps, rope_theta=c.rope_theta,
            tie_word_embeddings=c.tie_embeddings, hidden_act="silu",
            attention_bias=False, mlp_bias=False,
        )

    def to_hf(self):
        """Return an equivalent ``transformers.LlamaForCausalLM`` (same weights)."""
        from transformers import LlamaForCausalLM

        hf = LlamaForCausalLM(self.hf_config())
        sd = {}
        for k, v in self.state_dict().items():
            if k.startswith("lm_head."):
                sd[k] = v
            else:
                sd["model." + k] = v
        hf.load_state_dict(sd, strict=False)
        if self.config.tie_embeddings:
            hf.tie_weights()
        return hf.to(next(self.parameters()).dtype)

    @classmethod
    def from_hf(cls, hf_model) -> "PretrainLM":
        """Build from a ``LlamaForCausalLM`` (or compatible) model."""
        hc = hf_model.config
        rope_theta = getattr(hc, "rope_theta", None)
        if rope_theta is None:
            rope_theta = (getattr(hc, "rope_parameters", None) or {}).get("rope_theta", 10000.0)
        cfg = TransformerConfig(
            vocab_size=hc.vocab_size, dim=hc.hidden_size, n_layers=hc.num_hidden_layers,
            n_heads=hc.num_attention_heads,
            n_kv_heads=getattr(hc, "num_key_value_heads", None) or hc.num_attention_heads,
            hidden_dim=hc.intermediate_size, max_seq_len=hc.max_position_embeddings,
            norm_eps=hc.rms_norm_eps, rope_theta=rope_theta,
            tie_embeddings=bool(getattr(hc, "tie_word_embeddings", False)),
        )
        model = cls(cfg)
        sd = {}
        for k, v in hf_model.state_dict().items():
            sd[k[len("model."):] if k.startswith("model.") else k] = v
        model.load_state_dict(sd, strict=False)
        return model

    def save_hf(self, path: Union[str, os.PathLike], tokenizer=None) -> Path:
        """Export as a standard Hugging Face Llama folder (loadable with ``AutoModelForCausalLM``)."""
        hf = self.to_hf()
        hf.save_pretrained(str(path))
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained") and not hasattr(tokenizer, "name"):
            tokenizer.save_pretrained(str(path))
        return Path(path)


def build_text_model(preset: str = "small", vocab_size: int = 32000, backend: str = "native",
                     **overrides):
    """Create a randomly-initialised text model.

    Args:
        preset: one of :data:`TEXT_PRESETS` (``tiny``, ``mini``, ``small``, ``base``, ``medium``,
            ``large``, ``1b``, ``3b``, ``7b``).
        backend: ``"native"`` for :class:`PretrainLM` or ``"hf"`` for a ``LlamaForCausalLM``.
    """
    cfg = text_config(preset, vocab_size=vocab_size, **overrides)
    model = PretrainLM(cfg)
    return model.to_hf() if backend == "hf" else model


def parse_param_count(value) -> int:
    """``"50M"``, ``"1.3B"``, ``"500k"``, ``125000000`` -> int."""
    if isinstance(value, (int, float)):
        return int(value)
    s = str(value).strip().upper().replace("_", "").replace(",", "")
    mult = {"K": 1e3, "M": 1e6, "B": 1e9, "G": 1e9, "T": 1e12}
    if s and s[-1] in mult:
        return int(float(s[:-1]) * mult[s[-1]])
    return int(float(s))


def config_for_params(target, vocab_size: int = 32000, max_seq_len: int = 2048, head_dim: int = 64,
                      **overrides) -> TransformerConfig:
    """Design a transformer with roughly ``target`` parameters (e.g. ``"50M"``).

    Searches depth/width combinations with a sensible shape (width about 32-160x depth, 64-dim
    heads, grouped-query attention from ~300M up) and returns the closest one.
    """
    target = parse_param_count(target)
    best, best_score = None, float("inf")
    for layers in range(2, 97):
        # params ~= vocab*dim (tied) + layers * 12 * dim^2  -> solve for dim
        a, b, c = 12 * layers, vocab_size, -target
        dim = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
        step = head_dim if dim < 512 else (2 * head_dim if dim < 2048 else 4 * head_dim)
        for d in {max(head_dim, int(dim // step) * step), max(head_dim, int(dim // step + 1) * step)}:
            ratio = d / layers
            heads = max(1, d // head_dim)
            kv = heads
            if d >= 1024:
                kv = heads // 4 if heads % 4 == 0 else (heads // 2 if heads % 2 == 0 else heads)
            kw = dict(vocab_size=vocab_size, dim=d, n_layers=layers, n_heads=heads, n_kv_heads=kv,
                      max_seq_len=max_seq_len)
            kw.update({k: v for k, v in overrides.items() if v is not None})
            try:
                cfg = TransformerConfig(**kw)
            except ValueError:
                continue
            err = abs(cfg.num_params() - target) / target
            # prefer well-proportioned models: width ~64x depth when small, ~128x when large
            ideal = 64 if target < 3e8 else (96 if target < 2e9 else 128)
            score = err + 0.1 * abs(math.log(ratio / ideal))
            if score < best_score:
                best, best_score = cfg, score
    if best is None:
        raise ValueError(f"Could not design a model with {target} parameters")
    return best
