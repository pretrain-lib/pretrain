"""Weight file I/O.

Every loader returns a flat ``dict[str, torch.Tensor]`` (a *state dict*), and every
saver accepts one, so any format can be converted to any other:

>>> from pretrain.formats import convert
>>> convert("model.safetensors", "model.gguf", quant="q8_0")
>>> convert("model.gguf", "model.npz")

Supported extensions:

* ``.pt`` / ``.pth`` / ``.bin`` / ``.ckpt`` — PyTorch pickles (loaded with ``weights_only=True``)
* ``.safetensors`` (also sharded HF folders with ``*.safetensors.index.json``)
* ``.npz`` — NumPy archives (bf16 is stored as float32 and restored on load)
* ``.gguf`` — llama.cpp / ggml format (F32, F16, BF16 and quantized types such as Q8_0, Q4_0)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

import numpy as np
import torch

from ..utils import human_bytes, human_number, to_dtype

PathLike = Union[str, os.PathLike]
StateDict = Dict[str, torch.Tensor]

SUPPORTED_FORMATS = ("pt", "safetensors", "npz", "gguf")
_EXT = {
    ".pt": "pt", ".pth": "pt", ".bin": "pt", ".ckpt": "pt",
    ".safetensors": "safetensors", ".npz": "npz", ".gguf": "gguf",
}
_NPZ_DTYPES_KEY = "__pretrain_dtypes__"
_NPZ_META_KEY = "__pretrain_metadata__"
_GGUF_META_PREFIX = "pretrain."


def detect_format(path: PathLike) -> str:
    p = Path(path)
    if p.is_dir():
        return "dir"
    fmt = _EXT.get(p.suffix.lower())
    if fmt is None:
        raise ValueError(f"Can't tell the format of {p.name}; expected one of {sorted(_EXT)}")
    return fmt


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_state_dict(path: PathLike, device: str = "cpu", dtype=None, return_metadata: bool = False):
    """Load weights from any supported file (or an HF model folder) into a state dict.

    Args:
        path: file or directory.
        device: device to place tensors on.
        dtype: optionally cast floating point tensors (``"fp16"``, ``"bf16"``, ``torch.float32``...).
        return_metadata: also return a ``dict[str, str]`` of file metadata.
    """
    fmt = detect_format(path)
    loader = {"pt": _load_pt, "safetensors": _load_safetensors, "npz": _load_npz,
              "gguf": _load_gguf, "dir": _load_dir}[fmt]
    sd, meta = loader(Path(path))
    target = to_dtype(dtype)
    out = {}
    for k, v in sd.items():
        if target is not None and v.is_floating_point():
            v = v.to(target)
        out[k] = v.to(device) if device != "cpu" else v
    return (out, meta) if return_metadata else out


def _flatten_checkpoint(obj, prefix: str = "") -> StateDict:
    """Pull tensors out of a (possibly nested) checkpoint dict."""
    if isinstance(obj, torch.nn.Module):
        return obj.state_dict()
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model", "module", "ema"):
            if key in obj and isinstance(obj[key], (dict, torch.nn.Module)) and not prefix:
                inner = _flatten_checkpoint(obj[key])
                if inner:
                    return inner
        out: StateDict = {}
        for k, v in obj.items():
            name = f"{prefix}{k}"
            if isinstance(v, torch.Tensor):
                out[name] = v
            elif isinstance(v, dict):
                out.update(_flatten_checkpoint(v, prefix=name + "."))
        return out
    return {}


def _load_pt(path: Path):
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # pragma: no cover - depends on file contents
        raise RuntimeError(
            f"Could not safely load {path} with weights_only=True ({e}). If you trust this file, "
            "load it with torch.load(..., weights_only=False) yourself and pass the dict to "
            "save_state_dict()."
        ) from e
    sd = _flatten_checkpoint(obj)
    if not sd:
        raise ValueError(f"No tensors found in {path}")
    return sd, {}


def _load_safetensors(path: Path):
    from safetensors import safe_open

    sd: StateDict = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        for k in f.keys():
            sd[k] = f.get_tensor(k)
    return sd, meta


def _load_npz(path: Path):
    sd: StateDict = {}
    meta: Dict[str, str] = {}
    with np.load(path, allow_pickle=False) as data:
        dtypes = {}
        if _NPZ_DTYPES_KEY in data.files:
            dtypes = json.loads(str(data[_NPZ_DTYPES_KEY]))
        if _NPZ_META_KEY in data.files:
            meta = json.loads(str(data[_NPZ_META_KEY]))
        for k in data.files:
            if k in (_NPZ_DTYPES_KEY, _NPZ_META_KEY):
                continue
            t = torch.from_numpy(np.ascontiguousarray(data[k]))
            if k in dtypes:
                t = t.to(getattr(torch, dtypes[k]))
            sd[k] = t
    return sd, meta


def _load_gguf(path: Path):
    from gguf import GGUFReader, GGMLQuantizationType
    from gguf.quants import dequantize

    reader = GGUFReader(str(path))
    meta: Dict[str, str] = {}
    for field in reader.fields.values():
        if field.name.startswith("GGUF."):
            continue
        try:
            key = field.name
            if key.startswith(_GGUF_META_PREFIX):
                key = key[len(_GGUF_META_PREFIX):]
            meta[key] = str(_gguf_field_value(field))
        except Exception:
            pass
    sd: StateDict = {}
    for t in reader.tensors:
        shape = tuple(int(x) for x in reversed(t.shape.tolist()))
        qtype = GGMLQuantizationType(int(t.tensor_type))
        if qtype in (GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.F64,
                     GGMLQuantizationType.I8, GGMLQuantizationType.I16, GGMLQuantizationType.I32,
                     GGMLQuantizationType.I64):
            arr = np.array(t.data).reshape(shape)
            tensor = torch.from_numpy(arr)
        elif qtype == GGMLQuantizationType.BF16:
            raw = np.array(t.data).view(np.uint16).reshape(shape).astype(np.int16)
            tensor = torch.from_numpy(raw).view(torch.bfloat16)
        else:
            arr = dequantize(np.array(t.data), qtype).astype(np.float32).reshape(shape)
            tensor = torch.from_numpy(arr)
        sd[t.name] = tensor.clone()
    return sd, meta


def _gguf_field_value(field):
    from gguf import GGUFValueType

    if not field.types:
        return None
    if field.types[0] == GGUFValueType.STRING:
        return bytes(field.parts[field.data[0]]).decode("utf-8", errors="replace")
    if field.types[0] == GGUFValueType.ARRAY:
        vals = []
        for idx in field.data:
            part = field.parts[idx]
            if field.types[-1] == GGUFValueType.STRING:
                vals.append(bytes(part).decode("utf-8", errors="replace"))
            else:
                vals.append(part.tolist()[0] if len(part) == 1 else part.tolist())
        return vals
    val = field.parts[field.data[0]]
    return val.tolist()[0] if len(val) == 1 else val.tolist()


def _load_dir(path: Path):
    """Load an HF-style model folder (sharded or not)."""
    for index_name in ("model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json",
                       "pytorch_model.bin.index.json"):
        index = path / index_name
        if index.exists():
            files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
            sd: StateDict = {}
            for f in files:
                sd.update(load_state_dict(path / f))
            return sd, {}
    candidates: List[Path] = []
    for pattern in ("*.safetensors", "*.bin", "*.pt", "*.pth", "*.npz", "*.gguf"):
        candidates = sorted(path.glob(pattern))
        if candidates:
            break
    if not candidates:
        raise FileNotFoundError(f"No weight files found in {path}")
    sd = {}
    meta: Dict[str, str] = {}
    for f in candidates:
        part, m = load_state_dict(f, return_metadata=True)
        sd.update(part)
        meta.update(m)
    return sd, meta


# --------------------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------------------
def save_state_dict(
    state_dict: Union[StateDict, torch.nn.Module],
    path: PathLike,
    dtype=None,
    metadata: Optional[Dict[str, str]] = None,
    quant: Optional[str] = None,
    gguf_arch: str = "pretrain",
) -> Path:
    """Save a state dict (or a module's weights) to ``path``; the extension picks the format.

    Args:
        dtype: cast floating tensors before saving (e.g. ``"fp16"``).
        metadata: string key/values stored in the file (safetensors, npz, gguf).
        quant: GGUF only. ``"f32"``, ``"f16"``, ``"bf16"``, ``"q8_0"``, ``"q4_0"``, ``"q4_1"``,
            ``"q5_0"``, ``"q5_1"`` ... (any type your ``gguf`` version can quantize).
            1-D tensors (norms, biases) stay in F32 as llama.cpp expects.
        gguf_arch: value of ``general.architecture`` in the GGUF header.
    """
    if isinstance(state_dict, torch.nn.Module):
        state_dict = state_dict.state_dict()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = detect_format(path)
    target = to_dtype(dtype)
    sd: StateDict = {}
    for k, v in state_dict.items():
        if not isinstance(v, torch.Tensor):
            continue
        v = v.detach().cpu()
        if target is not None and v.is_floating_point():
            v = v.to(target)
        sd[k] = v
    metadata = {str(k): str(v) for k, v in (metadata or {}).items()}
    if quant is not None and fmt != "gguf":
        raise ValueError("quant= is only supported when saving .gguf files")
    if fmt == "pt":
        torch.save(sd, path)
    elif fmt == "safetensors":
        _save_safetensors(sd, path, metadata)
    elif fmt == "npz":
        _save_npz(sd, path, metadata)
    elif fmt == "gguf":
        _save_gguf(sd, path, metadata, quant, gguf_arch)
    else:
        raise ValueError(f"Can't save to {path}")
    return path


def _save_safetensors(sd: StateDict, path: Path, metadata: Dict[str, str]):
    from safetensors.torch import save_file

    # safetensors refuses tensors that share memory, so make every tensor own its storage.
    seen = set()
    clean = {}
    for k, v in sd.items():
        ptr = (v.untyped_storage().data_ptr(), v.storage_offset()) if v.numel() else None
        if ptr is not None and ptr in seen:
            v = v.clone()
        if ptr is not None:
            seen.add(ptr)
        clean[k] = v.contiguous()
    save_file(clean, str(path), metadata=metadata or None)


def _save_npz(sd: StateDict, path: Path, metadata: Dict[str, str]):
    arrays = {}
    dtypes = {}
    for k, v in sd.items():
        if v.dtype == torch.bfloat16:
            dtypes[k] = "bfloat16"
            v = v.float()
        arrays[k] = v.numpy()
    if dtypes:
        arrays[_NPZ_DTYPES_KEY] = np.array(json.dumps(dtypes))
    if metadata:
        arrays[_NPZ_META_KEY] = np.array(json.dumps(metadata))
    np.savez(path, **arrays)
    # np.savez appends .npz only if missing, so the path is already right.


def _save_gguf(sd: StateDict, path: Path, metadata: Dict[str, str], quant: Optional[str], arch: str):
    import gguf
    from gguf import GGMLQuantizationType as Q

    qname = (quant or "").lower()
    qtype = None
    if qname and qname not in ("f32", "fp32", "auto"):
        aliases = {"fp16": "F16", "f16": "F16", "bf16": "BF16"}
        name = aliases.get(qname, qname.upper())
        try:
            qtype = Q[name]
        except KeyError as e:
            raise ValueError(f"Unknown GGUF quant type {quant!r}") from e

    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_name(metadata.get("name", path.stem))
    writer.add_string(_GGUF_META_PREFIX + "format_version", "1")
    for k, v in metadata.items():
        if k in ("name", "format_version"):
            continue
        writer.add_string(k if "." in k else _GGUF_META_PREFIX + k, v)

    for name, t in sd.items():
        if t.dtype == torch.bool:
            t = t.to(torch.int8)
        if not t.is_floating_point():
            arr = t.numpy()
            if arr.dtype == np.int64:
                writer.add_tensor(name, arr, raw_dtype=Q.I64)
            elif arr.dtype in (np.int8, np.int16, np.int32):
                writer.add_tensor(name, arr)
            else:
                writer.add_tensor(name, arr.astype(np.int32))
            continue
        target = qtype
        if t.ndim < 2 and target is not None:
            target = None  # keep norms / biases in F32
        if target is None:
            if qtype is None and t.dtype in (torch.float16,):
                writer.add_tensor(name, t.numpy())
            elif qtype is None and t.dtype == torch.bfloat16:
                raw = t.contiguous().view(torch.int16).numpy().view(np.uint16)
                writer.add_tensor(name, raw, raw_shape=raw.shape, raw_dtype=Q.BF16)
            else:
                writer.add_tensor(name, t.float().numpy())
        elif target == Q.F16:
            writer.add_tensor(name, t.to(torch.float16).numpy())
        elif target == Q.BF16:
            raw = t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)
            writer.add_tensor(name, raw, raw_shape=raw.shape, raw_dtype=Q.BF16)
        else:
            arr = t.float().numpy()
            block = gguf.GGML_QUANT_SIZES[target][0]
            if arr.shape[-1] % block != 0:
                writer.add_tensor(name, arr.astype(np.float16))  # can't quantize this row size
                continue
            from gguf.quants import quantize

            qdata = quantize(arr, target)
            writer.add_tensor(name, qdata, raw_shape=qdata.shape, raw_dtype=target)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


# --------------------------------------------------------------------------------------
# Convert / inspect
# --------------------------------------------------------------------------------------
def convert(src: PathLike, dst: PathLike, dtype=None, quant: Optional[str] = None,
            metadata: Optional[Dict[str, str]] = None, gguf_arch: str = "pretrain") -> Path:
    """Convert a weight file (or HF model folder) to another format, chosen by ``dst``'s extension."""
    sd, meta = load_state_dict(src, return_metadata=True)
    meta = {k: v for k, v in meta.items() if not k.startswith("general.")}
    meta.update(metadata or {})
    return save_state_dict(sd, dst, dtype=dtype, metadata=meta, quant=quant, gguf_arch=gguf_arch)


def inspect(path: PathLike, max_rows: Optional[int] = 50, verbose: bool = True) -> dict:
    """Summarise a weight file: tensor names, shapes, dtypes, total parameters, metadata."""
    sd, meta = load_state_dict(path, return_metadata=True)
    rows = [(k, tuple(v.shape), str(v.dtype).replace("torch.", "")) for k, v in sd.items()]
    total = sum(v.numel() for v in sd.values())
    nbytes = sum(v.numel() * v.element_size() for v in sd.values())
    dtypes: Dict[str, int] = {}
    for _, _, d in rows:
        dtypes[d] = dtypes.get(d, 0) + 1
    info = {
        "path": str(path),
        "format": detect_format(path),
        "num_tensors": len(rows),
        "num_parameters": total,
        "bytes_in_memory": nbytes,
        "dtypes": dtypes,
        "metadata": meta,
        "tensors": rows,
    }
    if verbose:
        print(f"{path}  [{info['format']}]")
        print(f"  tensors: {len(rows)}   parameters: {human_number(total)}   "
              f"size in memory: {human_bytes(nbytes)}   dtypes: {dtypes}")
        if meta:
            shown = list(meta.items())[:12]
            for k, v in shown:
                v = v if len(v) < 80 else v[:77] + "..."
                print(f"  meta {k} = {v}")
        width = max((len(r[0]) for r in rows), default=10)
        for name, shape, d in rows[: max_rows or len(rows)]:
            print(f"  {name:<{width}}  {str(list(shape)):<22} {d}")
        if max_rows and len(rows) > max_rows:
            print(f"  ... {len(rows) - max_rows} more")
    return info


def iter_formats() -> Iterable[str]:
    return iter(SUPPORTED_FORMATS)
