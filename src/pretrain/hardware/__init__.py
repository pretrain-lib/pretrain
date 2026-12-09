"""Hardware detection, GPU benchmark and "what can I train?" report."""
from .benchmark import (
    CATALOG,
    GPUReport,
    ModelSpec,
    assess,
    detect,
    format_report,
    gpu_report,
    measure_bandwidth,
    measure_matmul_tflops,
    memory_needed,
    probe_max_text_model,
)

__all__ = [
    "CATALOG", "GPUReport", "ModelSpec", "assess", "detect", "format_report", "gpu_report",
    "measure_bandwidth", "measure_matmul_tflops", "memory_needed", "probe_max_text_model",
]
