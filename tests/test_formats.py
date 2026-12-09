import pytest
import torch

from pretrain.formats import convert, detect_format, inspect, load_state_dict, save_state_dict


@pytest.fixture
def sd():
    torch.manual_seed(0)
    return {
        "layer.weight": torch.randn(64, 64),
        "layer.bias": torch.randn(64),
        "emb": torch.randn(32, 64).to(torch.bfloat16),
        "half": torch.randn(8, 64).to(torch.float16),
        "ids": torch.arange(10),
    }


@pytest.mark.parametrize("ext", ["pt", "pth", "bin", "safetensors", "npz", "gguf"])
def test_roundtrip_exact(tmp_path, sd, ext):
    path = tmp_path / f"w.{ext}"
    save_state_dict(sd, path, metadata={"hello": "world"})
    out, meta = load_state_dict(path, return_metadata=True)
    assert set(out) == set(sd)
    for k in sd:
        assert out[k].dtype == sd[k].dtype, k
        assert torch.equal(out[k], sd[k]), k
    if ext in ("safetensors", "npz", "gguf"):
        assert meta.get("hello") == "world"


@pytest.mark.parametrize("quant,tol", [("f16", 1e-2), ("bf16", 5e-2), ("q8_0", 5e-2), ("q4_0", 0.6)])
def test_gguf_quant(tmp_path, sd, quant, tol):
    src = tmp_path / "w.safetensors"
    save_state_dict(sd, src)
    dst = convert(src, tmp_path / "q.gguf", quant=quant)
    out = load_state_dict(dst)
    assert out["layer.weight"].shape == sd["layer.weight"].shape
    assert (out["layer.weight"].float() - sd["layer.weight"]).abs().max() < tol
    assert torch.equal(out["layer.bias"], sd["layer.bias"])  # 1-D stays F32


def test_convert_chain(tmp_path, sd):
    p = tmp_path / "a.pt"
    save_state_dict(sd, p)
    for nxt in ("b.npz", "c.gguf", "d.safetensors", "e.pt"):
        p = convert(p, tmp_path / nxt)
    out = load_state_dict(p)
    for k in sd:
        assert torch.equal(out[k], sd[k])


def test_dtype_cast_and_inspect(tmp_path, sd):
    p = save_state_dict(sd, tmp_path / "w.safetensors", dtype="fp16")
    info = inspect(p, verbose=False)
    assert info["num_tensors"] == 5
    assert "float16" in info["dtypes"]


def test_module_and_nested_checkpoint(tmp_path):
    m = torch.nn.Linear(4, 4)
    torch.save({"model": m.state_dict(), "step": 3}, tmp_path / "ckpt.pt")
    out = load_state_dict(tmp_path / "ckpt.pt")
    assert set(out) == {"weight", "bias"}
    save_state_dict(m, tmp_path / "m.safetensors")
    assert torch.equal(load_state_dict(tmp_path / "m.safetensors")["weight"], m.weight.detach())


def test_shared_tensors_safetensors(tmp_path):
    w = torch.randn(4, 4)
    save_state_dict({"a": w, "b": w}, tmp_path / "s.safetensors")
    out = load_state_dict(tmp_path / "s.safetensors")
    assert torch.equal(out["a"], out["b"])


def test_directory_loading(tmp_path, sd):
    d = tmp_path / "model"
    save_state_dict(sd, d / "model.safetensors")
    assert detect_format(d) == "dir"
    assert set(load_state_dict(d)) == set(sd)


def test_unknown_extension(tmp_path):
    with pytest.raises(ValueError):
        detect_format(tmp_path / "x.zip")
