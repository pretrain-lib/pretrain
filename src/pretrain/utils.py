"""Small helpers shared across the library: devices, dtypes, seeding, formatting."""
from __future__ import annotations

import os
import random
from contextlib import nullcontext
from typing import Optional, Union

import numpy as np
import torch

DTYPES = {
    "fp32": torch.float32, "float32": torch.float32, "f32": torch.float32,
    "fp16": torch.float16, "float16": torch.float16, "f16": torch.float16, "half": torch.float16,
    "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
    "fp64": torch.float64, "float64": torch.float64,
}


def get_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Return the best available device (cuda > mps > xpu > cpu) unless one is given."""
    if device is not None and str(device) != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def bf16_supported(device: Optional[torch.device] = None) -> bool:
    device = get_device(device)
    if device.type == "cuda":
        return torch.cuda.is_bf16_supported()
    if device.type in ("cpu", "xpu"):
        return True
    if device.type == "mps":
        try:
            torch.zeros(1, dtype=torch.bfloat16, device="mps")
            return True
        except Exception:
            return False
    return False


def resolve_precision(precision: str, device: torch.device) -> str:
    """Turn ``"auto"`` into a concrete precision for the device.

    Returns one of ``"fp32"``, ``"fp16"``, ``"bf16"``.
    """
    precision = (precision or "auto").lower()
    if precision in ("float32", "f32", "no"):
        precision = "fp32"
    if precision in ("float16", "f16", "half"):
        precision = "fp16"
    if precision == "bfloat16":
        precision = "bf16"
    if precision == "auto":
        if device.type == "cuda":
            return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        if device.type == "mps":
            return "fp16"
        return "fp32"
    if precision not in ("fp32", "fp16", "bf16"):
        raise ValueError(f"Unknown precision {precision!r}; use auto, fp32, fp16 or bf16")
    return precision


def to_dtype(dtype: Union[str, torch.dtype, None]) -> Optional[torch.dtype]:
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    try:
        return DTYPES[dtype.lower()]
    except KeyError as e:
        raise ValueError(f"Unknown dtype {dtype!r}; choose from {sorted(DTYPES)}") from e


def autocast_context(device: torch.device, precision: str):
    """Autocast context for mixed precision (no-op for fp32)."""
    if precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    if device.type == "cpu" and dtype == torch.float16:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


def enable_fast_math() -> None:
    """Turn on TF32 matmuls / cuDNN autotune (safe speedups on Ampere+)."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def human_number(n: float) -> str:
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= div:
            return f"{n / div:.2f}{unit}"
    return f"{n:.0f}"


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.2f} TB"


def memory_used(device: torch.device) -> Optional[int]:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device)
    if device.type == "mps":
        try:
            return torch.mps.current_allocated_memory()
        except Exception:
            return None
    return None
