"""A compact, fast, general training loop with tqdm progress bars.

Features: automatic mixed precision (bf16 / fp16 with loss scaling), gradient accumulation,
gradient clipping, gradient checkpointing, ``torch.compile``, fused AdamW / 8-bit AdamW /
Adafactor, cosine or linear warmup schedules, EMA weights, periodic evaluation, resumable
checkpoints, JSONL logs, and optional multi-GPU via 🤗 Accelerate (``distributed=True`` and
launch with ``accelerate launch``).
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from ..utils import (
    autocast_context,
    enable_fast_math,
    get_device,
    human_bytes,
    human_number,
    resolve_precision,
    seed_everything,
    to_dtype,
)


@dataclass
class TrainConfig:
    output_dir: str = "runs/pretrain"
    max_steps: Optional[int] = None          # optimizer steps; overrides epochs when set
    epochs: float = 1.0
    batch_size: int = 8                      # per device, per micro-step
    grad_accum: int = 1
    lr: float = 3e-4
    min_lr_ratio: float = 0.1                # final LR = lr * min_lr_ratio (cosine/linear)
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    warmup_steps: Optional[int] = None       # default: 2% of total steps (max 1000)
    schedule: str = "cosine"                 # cosine | linear | constant
    max_grad_norm: Optional[float] = 1.0
    precision: str = "auto"                  # auto | fp32 | fp16 | bf16
    model_dtype: Optional[str] = None        # e.g. "bf16" to keep weights in bf16 (saves memory)
    compile: bool = False
    gradient_checkpointing: bool = False
    optimizer: str = "adamw"                 # adamw | adamw8bit | adafactor | sgd
    ema_decay: Optional[float] = None        # e.g. 0.9999 for diffusion
    eval_every: int = 0
    eval_batches: int = 50
    save_every: int = 0
    save_total_limit: int = 2
    log_every: int = 10
    num_workers: int = 0
    shuffle: bool = True
    seed: int = 0
    device: str = "auto"
    distributed: bool = False                # use 🤗 Accelerate
    resume_from: Optional[str] = None        # a checkpoint-* folder
    progress: bool = True

    def to_dict(self):
        return asdict(self)


def default_loss_fn(model, batch: Dict[str, Any]) -> torch.Tensor:
    out = model(**batch)
    if isinstance(out, dict):
        return out["loss"]
    if hasattr(out, "loss"):
        return out.loss
    return out


def _to_device(batch, device):
    if isinstance(batch, dict):
        return {k: _to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    return batch


class EMA:
    """Exponential moving average of trainable parameters."""

    def __init__(self, params, decay: float):
        self.decay = decay
        self.params = [p for p in params if p.requires_grad]
        self.shadow = [p.detach().clone().float() for p in self.params]

    @torch.no_grad()
    def update(self):
        for s, p in zip(self.shadow, self.params):
            s.lerp_(p.detach().float(), 1 - self.decay)

    @torch.no_grad()
    def copy_to_model(self):
        for s, p in zip(self.shadow, self.params):
            p.copy_(s.to(p.dtype))

    def state_dict(self):
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, sd):
        self.decay = sd["decay"]
        for s, v in zip(self.shadow, sd["shadow"]):
            s.copy_(v)


def build_optimizer(model: torch.nn.Module, cfg: TrainConfig, device: torch.device):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": cfg.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    groups = [g for g in groups if g["params"]]
    if not groups:
        raise ValueError("The model has no trainable parameters")
    name = cfg.optimizer.lower()
    if name == "adamw":
        kw = {}
        if device.type == "cuda" and all(p.is_cuda and p.is_floating_point() for g in groups for p in g["params"]):
            kw["fused"] = True
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=tuple(cfg.betas), **kw)
    if name in ("adamw8bit", "adamw_8bit", "adam8bit"):
        try:
            import bitsandbytes as bnb
        except ImportError as e:
            raise ImportError("adamw8bit needs bitsandbytes: pip install 'pretrain[quant]'") from e
        return bnb.optim.AdamW8bit(groups, lr=cfg.lr, betas=tuple(cfg.betas))
    if name == "adafactor":
        from transformers.optimization import Adafactor

        return Adafactor(groups, lr=cfg.lr, scale_parameter=False, relative_step=False, warmup_init=False)
    if name == "sgd":
        return torch.optim.SGD(groups, lr=cfg.lr, momentum=0.9)
    raise ValueError(f"Unknown optimizer {cfg.optimizer!r}")


def lr_lambda(step: int, total: int, warmup: int, schedule: str, min_ratio: float) -> float:
    if warmup and step < warmup:
        return (step + 1) / warmup
    if schedule == "constant":
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    if schedule == "linear":
        return 1.0 - (1.0 - min_ratio) * progress
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


class Trainer:
    """Train any ``nn.Module`` whose forward returns a loss (or provide ``loss_fn``).

    >>> trainer = Trainer(model, train_ds, TrainConfig(max_steps=1000, batch_size=16),
    ...                   collate_fn=PadCollator(pad_id))
    >>> history = trainer.train()
    """

    def __init__(
        self,
        model: torch.nn.Module,
        train_dataset: Dataset,
        config: Optional[TrainConfig] = None,
        eval_dataset: Optional[Dataset] = None,
        collate_fn: Optional[Callable] = None,
        loss_fn: Callable = default_loss_fn,
        save_fn: Optional[Callable[[torch.nn.Module, Path], None]] = None,
        callbacks: Optional[List[Callable[["Trainer", Dict[str, float]], None]]] = None,
        sample_fn: Optional[Callable[[torch.nn.Module, int], None]] = None,
    ):
        self.cfg = config or TrainConfig()
        self.model = model
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.collate_fn = collate_fn
        self.loss_fn = loss_fn
        self.save_fn = save_fn
        self.callbacks = callbacks or []
        self.sample_fn = sample_fn
        self.step = 0
        self.history: List[Dict[str, float]] = []
        self.accelerator = None

    # -- setup -----------------------------------------------------------------------
    def _loader(self, ds, shuffle):
        return DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=shuffle, drop_last=shuffle and len(ds) >= self.cfg.batch_size,
                          collate_fn=self.collate_fn, num_workers=self.cfg.num_workers,
                          pin_memory=self.device.type == "cuda", persistent_workers=self.cfg.num_workers > 0)

    def _setup(self):
        cfg = self.cfg
        seed_everything(cfg.seed)
        enable_fast_math()
        if cfg.distributed:
            from accelerate import Accelerator

            self.device = get_device(cfg.device)
            precision = resolve_precision(cfg.precision, self.device)
            self.accelerator = Accelerator(mixed_precision="no" if precision == "fp32" else precision,
                                           gradient_accumulation_steps=cfg.grad_accum)
            self.device = self.accelerator.device
        else:
            self.device = get_device(cfg.device)
        self.precision = resolve_precision(cfg.precision, self.device)
        if cfg.gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()
            if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
                self.model.config.use_cache = False
            if hasattr(self.model, "enable_input_require_grads"):
                try:
                    self.model.enable_input_require_grads()
                except Exception:
                    pass
        if cfg.model_dtype:
            self.model.to(to_dtype(cfg.model_dtype))
        self.model.to(self.device)
        self.model.train()
        self.train_loader = self._loader(self.train_dataset, cfg.shuffle)
        self.eval_loader = self._loader(self.eval_dataset, False) if self.eval_dataset is not None else None
        steps_per_epoch = max(1, len(self.train_loader) // cfg.grad_accum)
        self.total_steps = cfg.max_steps or max(1, int(steps_per_epoch * cfg.epochs))
        self.warmup = cfg.warmup_steps if cfg.warmup_steps is not None else min(1000, int(0.02 * self.total_steps))
        self.optimizer = build_optimizer(self.model, cfg, self.device)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lambda s: lr_lambda(s, self.total_steps, self.warmup, cfg.schedule, cfg.min_lr_ratio),
        )
        self.ema = EMA(self.model.parameters(), cfg.ema_decay) if cfg.ema_decay else None
        use_scaler = self.precision == "fp16" and self.accelerator is None and self.device.type in ("cuda", "xpu")
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=use_scaler) if use_scaler else None
        self.train_model = self.model
        if cfg.compile:
            self.train_model = torch.compile(self.model)
        if self.accelerator is not None:
            self.train_model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
                self.train_model, self.optimizer, self.train_loader, self.scheduler)
            if self.eval_loader is not None:
                self.eval_loader = self.accelerator.prepare(self.eval_loader)
        self.out_dir = Path(cfg.output_dir)
        self.is_main = self.accelerator is None or self.accelerator.is_main_process
        if self.is_main:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            (self.out_dir / "train_config.json").write_text(json.dumps(cfg.to_dict(), indent=2, default=str))
        if cfg.resume_from:
            self.load_checkpoint(cfg.resume_from)

    def _autocast(self):
        if self.accelerator is not None:
            return self.accelerator.autocast()
        return autocast_context(self.device, self.precision)

    # -- main loop -------------------------------------------------------------------
    def train(self) -> List[Dict[str, float]]:
        self._setup()
        cfg = self.cfg
        n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in self.model.parameters())
        if self.is_main:
            tqdm.write(f"[pretrain] device={self.device} precision={self.precision} "
                       f"params={human_number(n_total)} trainable={human_number(n_trainable)} "
                       f"steps={self.total_steps} batch={cfg.batch_size}x{cfg.grad_accum}")
        pbar = tqdm(total=self.total_steps, initial=self.step, desc="training", unit="step",
                    disable=not (cfg.progress and self.is_main), dynamic_ncols=True)
        smooth = None
        tokens_since, t0 = 0, time.perf_counter()
        micro = 0
        done = self.step >= self.total_steps
        epoch = 0
        while not done:
            if hasattr(self.train_loader, "sampler") and hasattr(self.train_loader.sampler, "set_epoch"):
                self.train_loader.sampler.set_epoch(epoch)
            for batch in self.train_loader:
                batch = _to_device(batch, self.device)
                if isinstance(batch, dict) and "input_ids" in batch and isinstance(batch["input_ids"], torch.Tensor):
                    tokens_since += int(batch["attention_mask"].sum()) if "attention_mask" in batch \
                        else batch["input_ids"].numel()
                else:
                    tokens_since += cfg.batch_size
                loss = self._micro_step(batch, micro)
                micro += 1
                if micro % cfg.grad_accum != 0:
                    continue
                grad_norm = self._optimizer_step()
                self.step += 1
                lval = float(loss)
                if math.isfinite(lval):
                    smooth = lval if smooth is None else 0.9 * smooth + 0.1 * lval
                elapsed = time.perf_counter() - t0
                rate = tokens_since / max(elapsed, 1e-9)
                post = {"loss": f"{smooth:.4f}" if smooth is not None else "nan",
                        "lr": f"{self.scheduler.get_last_lr()[0]:.2e}"}
                if isinstance(batch, dict) and "input_ids" in batch:
                    post["tok/s"] = human_number(rate)
                else:
                    post["img/s"] = f"{rate:.1f}"
                if self.device.type == "cuda":
                    post["mem"] = human_bytes(torch.cuda.max_memory_allocated(self.device))
                pbar.set_postfix(post, refresh=False)
                pbar.update(1)
                if self.step % cfg.log_every == 0 or self.step == self.total_steps:
                    rec = {"step": self.step, "loss": lval, "smooth_loss": smooth,
                           "lr": self.scheduler.get_last_lr()[0], "throughput": rate,
                           "grad_norm": grad_norm}
                    self._log(rec)
                    tokens_since, t0 = 0, time.perf_counter()
                if cfg.eval_every and self.eval_loader is not None and self.step % cfg.eval_every == 0:
                    ev = self.evaluate()
                    pbar.write(f"[eval] step {self.step}: " + ", ".join(f"{k}={v:.4f}" for k, v in ev.items()))
                    if self.sample_fn is not None and self.is_main:
                        self.sample_fn(self.model, self.step)
                if cfg.save_every and self.step % cfg.save_every == 0:
                    self.save_checkpoint()
                if self.step >= self.total_steps:
                    done = True
                    break
            epoch += 1
        pbar.close()
        if self.eval_loader is not None:
            ev = self.evaluate()
            if self.is_main:
                tqdm.write("[eval] final: " + ", ".join(f"{k}={v:.4f}" for k, v in ev.items()))
        self.save_final()
        return self.history

    def _micro_step(self, batch, micro: int) -> torch.Tensor:
        cfg = self.cfg
        if self.accelerator is not None:
            with self.accelerator.accumulate(self.train_model):
                with self._autocast():
                    loss = self.loss_fn(self.train_model, batch)
                self.accelerator.backward(loss)
            return loss.detach()
        with self._autocast():
            loss = self.loss_fn(self.train_model, batch)
        scaled = loss / cfg.grad_accum
        if not torch.isfinite(loss):
            return loss.detach()
        if self.scaler is not None:
            self.scaler.scale(scaled).backward()
        else:
            scaled.backward()
        return loss.detach()

    def _optimizer_step(self) -> Optional[float]:
        cfg = self.cfg
        gn = None
        params = [p for p in self.model.parameters() if p.requires_grad]
        if self.accelerator is not None:
            if cfg.max_grad_norm and self.accelerator.sync_gradients:
                gn = float(self.accelerator.clip_grad_norm_(params, cfg.max_grad_norm))
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
        else:
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
            if cfg.max_grad_norm:
                gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if gn is None or math.isfinite(gn):
                    self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
        if self.ema is not None:
            self.ema.update()
        return gn

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        if self.eval_loader is None:
            return {}
        self.train_model.eval()
        losses = []
        for i, batch in enumerate(self.eval_loader):
            if i >= self.cfg.eval_batches:
                break
            batch = _to_device(batch, self.device)
            with self._autocast():
                losses.append(float(self.loss_fn(self.train_model, batch)))
        self.train_model.train()
        loss = sum(losses) / max(1, len(losses))
        res = {"eval_loss": loss}
        if loss < 20:
            res["eval_ppl"] = math.exp(loss)
        self._log({"step": self.step, **res})
        return res

    # -- persistence -----------------------------------------------------------------
    def _log(self, rec: Dict[str, Any]):
        self.history.append(rec)
        for cb in self.callbacks:
            cb(self, rec)
        if self.is_main:
            with open(self.out_dir / "log.jsonl", "a") as f:
                f.write(json.dumps(rec, default=float) + "\n")

    def _unwrapped(self):
        if self.accelerator is not None:
            return self.accelerator.unwrap_model(self.train_model)
        return self.model

    def save_checkpoint(self, path: Optional[Path] = None) -> Path:
        """Save trainable weights + optimizer/scheduler/scaler state (resumable)."""
        from ..formats import save_state_dict

        path = Path(path or self.out_dir / f"checkpoint-{self.step}")
        if not self.is_main:
            return path
        path.mkdir(parents=True, exist_ok=True)
        model = self._unwrapped()
        trainable = {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}
        save_state_dict(trainable, path / "trainable.safetensors")
        state = {"step": self.step, "optimizer": self.optimizer.state_dict(),
                 "scheduler": self.scheduler.state_dict()}
        if self.scaler is not None:
            state["scaler"] = self.scaler.state_dict()
        if self.ema is not None:
            state["ema"] = self.ema.state_dict()
        torch.save(state, path / "trainer_state.pt")
        ckpts = sorted(self.out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        for old in ckpts[: -self.cfg.save_total_limit] if self.cfg.save_total_limit else []:
            import shutil

            shutil.rmtree(old, ignore_errors=True)
        return path

    def load_checkpoint(self, path):
        from ..formats import load_state_dict

        path = Path(path)
        sd = load_state_dict(path / "trainable.safetensors")
        model = self._unwrapped()
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected[:5]}")
        state = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=False)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if self.scaler is not None and "scaler" in state:
            self.scaler.load_state_dict(state["scaler"])
        if self.ema is not None and "ema" in state:
            self.ema.load_state_dict(state["ema"])
        self.step = int(state["step"])
        tqdm.write(f"[pretrain] resumed from {path} at step {self.step}")

    def save_final(self) -> Path:
        out = self.out_dir / "final"
        if self.accelerator is not None:
            self.accelerator.wait_for_everyone()
        if not self.is_main:
            return out
        model = self._unwrapped()
        if self.ema is not None:
            self.ema.copy_to_model()
        if self.save_fn is not None:
            self.save_fn(model, out)
        elif hasattr(model, "save_pretrained"):
            model.save_pretrained(str(out))
        else:
            from ..formats import save_state_dict

            save_state_dict(model.state_dict(), out / "model.safetensors")
        tqdm.write(f"[pretrain] saved to {out}")
        return out
