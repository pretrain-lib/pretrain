import json

from pretrain import __version__
from pretrain.cli import main
from pretrain.formats import load_state_dict, save_state_dict
from pretrain.hardware import CATALOG, GPUReport, assess, gpu_report, probe_max_text_model

GB = 1024 ** 3


def test_assess_scales_with_memory():
    small = GPUReport(device="cuda:0", backend="cuda", name="fake 8GB", total_memory=8 * GB,
                      free_memory=8 * GB, bf16=True, tflops={"bf16": 50.0})
    big = GPUReport(device="cuda:0", backend="cuda", name="fake 80GB", total_memory=80 * GB,
                    free_memory=80 * GB, bf16=True, tflops={"bf16": 300.0})
    seven_b = next(s for s in CATALOG if s.name.startswith("text 7"))
    assert assess(seven_b, small)["best"] in ("qlora", "none")
    assert assess(seven_b, big)["best"] in ("full-8bit", "lora", "full")
    tiny = CATALOG[0]
    assert assess(tiny, small)["best"] == "full"


def test_gpu_report_quick_runs():
    r = gpu_report(device="cpu", quick=True, verbose=False)
    assert r.tflops["fp32"] > 0
    assert len(r.verdicts) == len(CATALOG)
    assert r.can_train("text 10M") == "full"
    assert isinstance(r.can_train(1e6), str)
    json.loads(r.to_json())


def test_probe_cpu():
    res = probe_max_text_model("cpu", seq_len=32, presets=["tiny"], verbose=False)
    assert res["largest"]["preset"] == "tiny"


def test_cli_convert_inspect(tmp_path, capsys):
    import torch

    save_state_dict({"w": torch.randn(32, 32)}, tmp_path / "a.safetensors")
    assert main(["convert", str(tmp_path / "a.safetensors"), str(tmp_path / "a.gguf"), "--quant", "q8_0"]) == 0
    assert main(["inspect", str(tmp_path / "a.gguf")]) == 0
    assert "parameters" in capsys.readouterr().out
    assert load_state_dict(tmp_path / "a.gguf")["w"].shape == (32, 32)


def test_cli_presets_and_train_generate(tmp_path, capsys):
    assert main(["presets"]) == 0
    (tmp_path / "c.txt").write_text("hello world. " * 300)
    out = tmp_path / "run"
    assert main(["train-text", "--data", str(tmp_path / "c.txt"), "--preset", "tiny", "--seq-len", "32",
                 "--steps", "3", "--batch-size", "4", "--device", "cpu", "--out", str(out)]) == 0
    assert main(["generate", "--model", str(out / "final"), "--prompt", "hello", "--max-new-tokens", "5",
                 "--device", "cpu"]) == 0
    assert main(["export-hf", "--model", str(out / "final"), "--out", str(tmp_path / "hf")]) == 0
    from transformers import AutoModelForCausalLM

    AutoModelForCausalLM.from_pretrained(str(tmp_path / "hf"))


def test_lazy_top_level():
    import pretrain

    assert __version__
    assert callable(pretrain.convert)
    assert callable(pretrain.gpu_report)
