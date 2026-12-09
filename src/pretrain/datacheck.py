"""Is my data enough for this model?  ("Chinchilla" token budgeting)

Rule of thumb from Hoffmann et al. 2022: compute-optimal training uses about **20 tokens per
parameter**. Much less and a model from scratch mostly memorizes; more is fine (small models
trained far past 20 tokens/param keep improving, e.g. Llama-3 8B saw ~1900).
Repeating data helps for up to about 4 epochs, then gains drop quickly (Muennighoff et al. 2023).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional

from .utils import human_number

TOKENS_PER_PARAM = 20.0


@dataclass
class DataCheck:
    tokens: int
    params: int
    tokens_per_param: float
    verdict: str            # "far-too-little" | "too-little" | "low" | "good" | "plenty"
    ok: bool
    tokens_needed: int      # for ~20 tokens/param
    recommended_params: int
    recommended_preset: Optional[str]
    planned_tokens: Optional[int] = None
    epochs: Optional[float] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)

    def summary(self) -> str:
        icon = {"far-too-little": "✗", "too-little": "✗", "low": "!", "good": "✓", "plenty": "✓"}[self.verdict]
        lines = [
            f"{icon} data check: {human_number(self.tokens)} tokens for a {human_number(self.params)}-param model "
            f"= {self.tokens_per_param:.3g} tokens/param ({self.verdict.replace('-', ' ')}; ~{TOKENS_PER_PARAM:.0f} is compute-optimal)",
            f"  for this model size you want ~{human_number(self.tokens_needed)} tokens; "
            f"this data suits ~{human_number(self.recommended_params)} params"
            + (f" (preset '{self.recommended_preset}')" if self.recommended_preset else ""),
        ]
        if self.planned_tokens is not None:
            lines.append(f"  planned training: {human_number(self.planned_tokens)} tokens = {self.epochs:.2f} epochs")
        lines += [f"  - {n}" for n in self.notes]
        return "\n".join(lines)

    def print(self):
        print(self.summary())


def check_data(tokens: int, params, max_steps: Optional[int] = None, batch_size: Optional[int] = None,
               seq_len: Optional[int] = None, grad_accum: int = 1, vocab_size: int = 32000) -> DataCheck:
    """Judge whether ``tokens`` of training data is enough for a model with ``params`` parameters.

    If ``max_steps``, ``batch_size`` and ``seq_len`` are given it also reports how many epochs
    the planned run makes over the data.
    """
    from .models.transformer import TEXT_PRESETS, parse_param_count, text_config

    params = parse_param_count(params)
    tokens = int(tokens)
    ratio = tokens / max(1, params)
    if ratio < 1:
        verdict = "far-too-little"
    elif ratio < 5:
        verdict = "too-little"
    elif ratio < 15:
        verdict = "low"
    elif ratio <= 60:
        verdict = "good"
    else:
        verdict = "plenty"
    rec_params = int(tokens / TOKENS_PER_PARAM)
    rec_preset = None
    for name in TEXT_PRESETS:
        if text_config(name, vocab_size=vocab_size).num_params() <= rec_params:
            rec_preset = name
    notes: List[str] = []
    if verdict in ("far-too-little", "too-little"):
        more = human_number(params * TOKENS_PER_PARAM - tokens)
        if rec_params < 1_000_000:
            notes.append(f"the model will mostly memorize; get ~{more} more tokens "
                         "(even a ~1M-param model wants ~20M tokens)")
        else:
            notes.append(f"the model will mostly memorize; get ~{more} more tokens or use a smaller model "
                         f"(try --params {human_number(rec_params)})")
    elif verdict == "low":
        notes.append("workable, but a smaller model or more data (or 2-4 epochs) will likely give lower loss")
    elif verdict == "plenty":
        notes.append("you could afford a bigger model, or train this one for fewer steps")
    planned = epochs = None
    if max_steps and batch_size and seq_len:
        planned = int(max_steps * batch_size * grad_accum * seq_len)
        epochs = planned / max(1, tokens)
        if epochs > 4:
            notes.append(f"{epochs:.1f} epochs repeats the data a lot; past ~4 epochs gains fade and overfitting grows")
        elif epochs < 0.5 and verdict not in ("far-too-little", "too-little"):
            notes.append(f"the run only sees {epochs * 100:.0f}% of the data; raise --steps to use all of it")
    ok = verdict in ("low", "good", "plenty") and (epochs is None or epochs <= 4 or verdict == "plenty")
    return DataCheck(tokens=tokens, params=params, tokens_per_param=ratio, verdict=verdict, ok=ok,
                     tokens_needed=int(params * TOKENS_PER_PARAM), recommended_params=rec_params,
                     recommended_preset=rec_preset, planned_tokens=planned, epochs=epochs, notes=notes)
