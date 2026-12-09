"""GPU test: measure your accelerator and report which models it can train.

>>> from pretrain.hardware import gpu_report
>>> report = gpu_report()          # measures TFLOPS + bandwidth, prints a table
>>> report.can_train("7B")         # "qlora"

Steps:
1. Detect the device (CUDA / ROCm / Apple MPS / Intel XPU / CPU), memory, capabilities.
2. Measure real matmul throughput (fp32, tf32, fp16, bf16) and memory bandwidth.
3. Optionally *probe*: actually build increasingly large transformers and run real training steps
   until memory runs out, to find the largest model that trains in practice.
4. Estimate, for a catalogue of text and image model sizes, whether you can do full training,
   LoRA, QLoRA or only inference, and how fast.
"""
from __future__ import annotations

import gc
import json
import math
import platform
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import torch

from ..utils import get_device, human_bytes, human_number

GB = 1024 ** 3


@dataclass
class ModelSpec:
    name: str
    kind: str          # "text" or "image"
    params: float      # parameters in the trained network
    dim: int = 0       # hidden size (text)
    layers: int = 0
    frozen_params: float = 0.0   # e.g. VAE + text encoder for image models
    activation_gb: float = 0.0   # image models: activations per sample (with checkpointing)


# Representative sizes (architecture classes, not specific checkpoints).
CATALOG: List[ModelSpec] = [
    ModelSpec("text 10M (tiny)", "text", 10e6, 256, 6),
    ModelSpec("text 125M (GPT-2 small class)", "text", 125e6, 768, 12),
    ModelSpec("text 350M", "text", 350e6, 1024, 24),
    ModelSpec("text 0.5B", "text", 0.5e9, 896, 24),
    ModelSpec("text 1B", "text", 1.2e9, 2048, 16),
    ModelSpec("text 3B", "text", 3.2e9, 3072, 28),
    ModelSpec("text 7-8B", "text", 8.0e9, 4096, 32),
    ModelSpec("text 13-14B", "text", 14e9, 5120, 40),
    ModelSpec("text 32-34B", "text", 33e9, 6656, 60),
    ModelSpec("text 70B", "text", 70e9, 8192, 80),
    ModelSpec("image tiny (pixel 32px)", "image", 1e6, activation_gb=0.01),
    ModelSpec("image small (pixel 64px)", "image", 30e6, activation_gb=0.1),
    ModelSpec("image base (pixel 64px)", "image", 120e6, activation_gb=0.25),
    ModelSpec("image SD1.5-class UNet (512px)", "image", 860e6, frozen_params=207e6, activation_gb=1.2),
    ModelSpec("image SDXL-class UNet (1024px)", "image", 2.6e9, frozen_params=900e6, activation_gb=3.0),
    ModelSpec("image 12B DiT/Flux-class (1024px)", "image", 12e9, frozen_params=5e9, activation_gb=6.0),
]


@dataclass
class GPUReport:
    device: str
    backend: str
    name: str
    total_memory: int
    free_memory: int
    compute_capability: Optional[str] = None
    multiprocessors: Optional[int] = None
    bf16: bool = False
    fp16: bool = True
    flash_attention: bool = False
    torch_version: str = torch.__version__
    tflops: Dict[str, float] = field(default_factory=dict)
    bandwidth_gbs: Optional[float] = None
    probe: Optional[Dict[str, object]] = None
    verdicts: List[Dict[str, object]] = field(default_factory=list)

    # ------------------------------------------------------------------------------
    @property
    def best_tflops(self) -> float:
        keys = ("bf16", "fp16") if self.bf16 or self.fp16 else ("fp32",)
        vals = [self.tflops.get(k, 0.0) for k in keys] + [self.tflops.get("fp32", 0.0)]
        return max(vals) if vals else 0.0

    def can_train(self, name_or_params) -> str:
        """Best training mode for a catalogue model (by name substring) or a parameter count."""
        if isinstance(name_or_params, (int, float)):
            spec = ModelSpec(f"{human_number(name_or_params)}", "text", float(name_or_params),
                             *_guess_shape(float(name_or_params)))
            return assess(spec, self)["best"]
        for v in self.verdicts:
            if str(name_or_params).lower() in v["model"].lower():
                return v["best"]
        raise KeyError(name_or_params)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str, **kw)

    def print(self) -> None:
        print(format_report(self))


# --------------------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------------------
def detect(device=None) -> GPUReport:
    dev = get_device(device)
    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        free, total = torch.cuda.mem_get_info(idx)
        backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
        flash = False
        try:
            flash = torch.backends.cuda.flash_sdp_enabled() and props.major >= 8
        except Exception:
            pass
        return GPUReport(
            device=f"cuda:{idx}", backend=backend, name=props.name, total_memory=total, free_memory=free,
            compute_capability=f"{props.major}.{props.minor}", multiprocessors=props.multi_processor_count,
            bf16=torch.cuda.is_bf16_supported(), fp16=True, flash_attention=flash,
        )
    if dev.type == "mps":
        total = _system_memory()
        try:
            rec = torch.mps.recommended_max_memory()
            total = rec or total
        except Exception:
            pass
        from ..utils import bf16_supported

        return GPUReport(device="mps", backend="mps", name=f"Apple {platform.machine()} GPU",
                         total_memory=total, free_memory=total, bf16=bf16_supported(dev), fp16=True)
    if dev.type == "xpu":
        props = torch.xpu.get_device_properties(0)
        return GPUReport(device="xpu", backend="xpu", name=props.name, total_memory=props.total_memory,
                         free_memory=props.total_memory, bf16=True, fp16=True)
    mem = _system_memory()
    return GPUReport(device="cpu", backend="cpu", name=platform.processor() or platform.machine() or "CPU",
                     total_memory=mem, free_memory=mem, bf16=True, fp16=False)


def _system_memory() -> int:
    try:
        import os

        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except Exception:
        return 8 * GB


def _sync(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "xpu":
        torch.xpu.synchronize()


# --------------------------------------------------------------------------------------
# Micro-benchmarks
# --------------------------------------------------------------------------------------
def measure_matmul_tflops(device=None, dtype=torch.float16, size: Optional[int] = None,
                          seconds: float = 0.6, tf32: bool = False) -> float:
    dev = get_device(device)
    if size is None:
        size = 8192 if dev.type == "cuda" else (4096 if dev.type in ("mps", "xpu") else 1024)
    old = None
    if dev.type == "cuda":
        old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = tf32
    try:
        a = torch.randn(size, size, device=dev, dtype=dtype)
        b = torch.randn(size, size, device=dev, dtype=dtype)
        for _ in range(2):
            a @ b
        _sync(dev)
        n, t0 = 0, time.perf_counter()
        while True:
            a @ b
            n += 1
            if n % 4 == 0:
                _sync(dev)
                if time.perf_counter() - t0 > seconds:
                    break
        _sync(dev)
        dt = time.perf_counter() - t0
        del a, b
        return 2 * size ** 3 * n / dt / 1e12
    except Exception:
        return 0.0
    finally:
        if old is not None:
            torch.backends.cuda.matmul.allow_tf32 = old


def measure_bandwidth(device=None, mb: int = 512, seconds: float = 0.5) -> float:
    """Device memory copy bandwidth in GB/s (read + write)."""
    dev = get_device(device)
    if dev.type == "cpu":
        mb = min(mb, 256)
    n = mb * 1024 * 1024 // 4
    try:
        x = torch.empty(n, device=dev, dtype=torch.float32)
        y = torch.empty_like(x)
        y.copy_(x)
        _sync(dev)
        k, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            y.copy_(x)
            k += 1
            if k % 8 == 0:
                _sync(dev)
        _sync(dev)
        dt = time.perf_counter() - t0
        del x, y
        return 2 * n * 4 * k / dt / 1e9
    except Exception:
        return 0.0


# --------------------------------------------------------------------------------------
# Estimation
# --------------------------------------------------------------------------------------
def _guess_shape(params: float):
    """Rough (dim, layers) for a transformer with this many parameters."""
    for spec in CATALOG:
        if spec.kind == "text" and spec.params >= params * 0.8:
            return spec.dim, spec.layers
    layers = max(4, int(round((params / 12) ** (1 / 3) / 12)))
    dim = int(math.sqrt(params / (12 * layers)))
    return dim, layers


def text_activation_bytes(dim: int, layers: int, seq_len: int = 2048, batch: int = 1,
                          checkpointing: bool = True) -> float:
    """Activation memory estimate (16-bit, flash attention) for one micro-batch."""
    per_layer = 34 * seq_len * batch * dim  # Korthikanti et al., without the attention-score term
    if checkpointing:
        return 2 * seq_len * batch * dim * layers + per_layer
    return per_layer * layers


def memory_needed(spec: ModelSpec, mode: str, seq_len: int = 2048) -> float:
    """Bytes needed to train ``spec`` in ``mode`` (full | lora | qlora | inference)."""
    P = spec.params
    overhead = 0.6 * GB  # CUDA context, allocator fragmentation, buffers
    if spec.kind == "text":
        act = text_activation_bytes(spec.dim, spec.layers, seq_len)
        # logits for the batch in fp32 (vocab ~ 32-150k)
        act += seq_len * 64000 * 4
    else:
        act = spec.activation_gb * GB
    frozen16 = spec.frozen_params * 2
    if mode == "full":
        # bf16 mixed precision with fp32 master weights: weights 4 + grads 4 + Adam 8 = 16 B/param
        return P * 16 + act + frozen16 + overhead
    if mode == "full-8bit":
        # bf16 weights + grads, 8-bit Adam states: 2 + 2 + 2 = 6 B/param (+ fp32 copies avoided)
        return P * 6 + act + frozen16 + overhead
    lora_frac = 0.01  # adapters ~1% of params incl. optimizer states
    if mode == "lora":
        return P * 2 + P * lora_frac * 16 + act + frozen16 + overhead
    if mode == "qlora":
        return P * 0.55 + P * lora_frac * 16 + act * 1.1 + frozen16 + overhead
    if mode == "inference":
        return P * 2 + frozen16 + overhead + (act / max(1, spec.layers or 1) if spec.kind == "text" else act / 2)
    raise ValueError(mode)


def assess(spec: ModelSpec, report: GPUReport, seq_len: int = 2048, mfu: float = 0.35) -> Dict[str, object]:
    budget = report.total_memory * (0.92 if report.backend != "cpu" else 0.6)
    modes = {m: memory_needed(spec, m, seq_len) for m in ("full", "full-8bit", "lora", "qlora", "inference")}
    fits = {m: need <= budget for m, need in modes.items()}
    if report.backend == "mps" or report.backend == "cpu":
        fits["qlora"] = False  # bitsandbytes 4-bit needs CUDA (or ROCm builds)
        fits["full-8bit"] = False
    best = "none"
    for m in ("full", "full-8bit", "lora", "qlora", "inference"):
        if fits[m]:
            best = m
            break
    tput = None
    flops = report.best_tflops * 1e12 * mfu
    if flops > 0:
        if spec.kind == "text":
            per_tok = 6 * spec.params if best.startswith("full") else 4 * spec.params  # LoRA skips weight grads
            tput = flops / per_tok if best not in ("inference", "none") else None
        else:
            # ~ 3x forward FLOPs per sample; forward ~ 2 * params * (tokens-equivalent)
            tput = None
    return {
        "model": spec.name, "kind": spec.kind, "params": spec.params,
        "best": best, "fits": fits,
        "memory_gb": {m: round(v / GB, 2) for m, v in modes.items()},
        "est_tokens_per_s": round(tput) if tput else None,
    }


# --------------------------------------------------------------------------------------
# Real probe
# --------------------------------------------------------------------------------------
def probe_max_text_model(device=None, seq_len: int = 1024, batch_size: int = 1, precision: str = "auto",
                         gradient_checkpointing: bool = True, presets=None, verbose: bool = True) -> Dict[str, object]:
    """Actually train a few steps of growing models until memory runs out.

    Returns the largest preset that completed a full forward/backward/optimizer step,
    with its measured peak memory and tokens/s.
    """
    from tqdm.auto import tqdm

    from ..models import TEXT_PRESETS, PretrainLM, text_config
    from ..utils import autocast_context, resolve_precision

    dev = get_device(device)
    prec = resolve_precision(precision, dev)
    order = presets or list(TEXT_PRESETS)
    best = None
    results = []
    for name in tqdm(order, desc="probing", disable=not verbose):
        model = opt = None
        try:
            cfg = text_config(name, vocab_size=32000, max_seq_len=seq_len)
            model = PretrainLM(cfg).to(dev)
            if gradient_checkpointing:
                model.gradient_checkpointing_enable()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=dev.type == "cuda")
            ids = torch.randint(0, 32000, (batch_size, seq_len), device=dev)
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            times = []
            for i in range(3):
                _sync(dev)
                t0 = time.perf_counter()
                with autocast_context(dev, prec):
                    loss = model(ids, labels=ids)["loss"]
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                _sync(dev)
                times.append(time.perf_counter() - t0)
                if dev.type == "cpu" and times[-1] > 20:
                    raise RuntimeError("too slow on CPU")
            peak = torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None
            res = {"preset": name, "params": cfg.num_params(), "ok": True,
                   "tokens_per_s": round(batch_size * seq_len / min(times[1:])), "peak_memory": peak}
            best = res
        except (torch.OutOfMemoryError, RuntimeError) as e:  # noqa: PERF203
            res = {"preset": name, "ok": False, "error": str(e).split("\n")[0][:120]}
        finally:
            del model, opt
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            elif dev.type == "mps":
                torch.mps.empty_cache()
        results.append(res)
        if not res["ok"]:
            break
    return {"largest": best, "results": results, "seq_len": seq_len, "batch_size": batch_size,
            "precision": prec, "gradient_checkpointing": gradient_checkpointing}


# --------------------------------------------------------------------------------------
def gpu_report(device=None, quick: bool = False, probe: bool = False, seq_len: int = 2048,
               verbose: bool = True) -> GPUReport:
    """Run the full GPU test and return a :class:`GPUReport` (also printed if ``verbose``)."""
    from tqdm.auto import tqdm

    report = detect(device)
    dev = torch.device(report.device)
    secs = 0.2 if quick else 0.6
    tests = [("fp32", torch.float32, False)]
    if dev.type == "cuda":
        tests.append(("tf32", torch.float32, True))
    if report.fp16:
        tests.append(("fp16", torch.float16, False))
    if report.bf16:
        tests.append(("bf16", torch.bfloat16, False))
    size = 512 if (quick and dev.type == "cpu") else None
    for name, dt, tf32 in tqdm(tests, desc="matmul", disable=not verbose, leave=False):
        report.tflops[name] = round(measure_matmul_tflops(dev, dt, size=size, seconds=secs, tf32=tf32), 2)
    report.bandwidth_gbs = round(measure_bandwidth(dev, mb=64 if quick else 512, seconds=secs / 2), 1)
    if probe:
        report.probe = probe_max_text_model(dev, seq_len=min(seq_len, 1024), verbose=verbose)
    report.verdicts = [assess(s, report, seq_len) for s in CATALOG]
    if verbose:
        report.print()
    return report


_LABEL = {"full": "full train", "full-8bit": "full (8-bit Adam)", "lora": "LoRA", "qlora": "QLoRA (4-bit)",
          "inference": "inference only", "none": "no"}


def format_report(r: GPUReport) -> str:
    lines = []
    lines.append("=" * 78)
    lines.append(f" pretrain GPU test  |  {r.name}  [{r.backend}]")
    lines.append("=" * 78)
    lines.append(f" memory      : {human_bytes(r.total_memory)} total, {human_bytes(r.free_memory)} free")
    if r.compute_capability:
        lines.append(f" compute cap : {r.compute_capability}  ({r.multiprocessors} SMs)")
    lines.append(f" bf16 / fp16 : {'yes' if r.bf16 else 'no'} / {'yes' if r.fp16 else 'no'}"
                 f"   flash attention: {'yes' if r.flash_attention else 'no'}   torch {r.torch_version}")
    lines.append(" matmul      : " + "   ".join(f"{k} {v:.2f} TFLOPS" for k, v in r.tflops.items()))
    if r.bandwidth_gbs:
        lines.append(f" bandwidth   : {r.bandwidth_gbs:.0f} GB/s")
    if r.probe:
        lg = r.probe.get("largest")
        if lg:
            pk = f", peak {human_bytes(lg['peak_memory'])}" if lg.get("peak_memory") else ""
            lines.append(f" real probe  : largest trainable preset '{lg['preset']}' "
                         f"({human_number(lg['params'])} params) at seq {r.probe['seq_len']}, "
                         f"{lg['tokens_per_s']:,} tok/s{pk}")
        else:
            lines.append(" real probe  : no preset could train")
    lines.append("-" * 78)
    lines.append(f" {'model':<36}{'best option':<20}{'full GB':>9}{'LoRA GB':>9}  est tok/s")
    lines.append("-" * 78)
    for v in r.verdicts:
        tok = f"{v['est_tokens_per_s']:,}" if v.get("est_tokens_per_s") else "-"
        lines.append(f" {v['model']:<36}{_LABEL[v['best']]:<20}{v['memory_gb']['full']:>9.1f}"
                     f"{v['memory_gb']['lora']:>9.1f}  {tok}")
    lines.append("-" * 78)
    lines.append(" Estimates: batch 1, seq 2048, gradient checkpointing, bf16 mixed precision, AdamW.")
    lines.append(" Run with --probe to verify with real training steps.")
    return "\n".join(lines)
