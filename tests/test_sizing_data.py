import json

import pytest

from pretrain.cli import main
from pretrain.data import iter_documents, parse_hf_spec, tokenize_corpus
from pretrain.datacheck import check_data
from pretrain.logo import LOGO, banner
from pretrain.models.transformer import config_for_params, parse_param_count
from pretrain.tokenizers import ByteTokenizer
from pretrain.training import check_corpus, pretrain_text, text_model_config


@pytest.mark.parametrize("target", ["10M", "50M", "125M", "1B", "7B"])
def test_config_for_params_close(target):
    cfg = config_for_params(target)
    assert abs(cfg.num_params() - parse_param_count(target)) / parse_param_count(target) < 0.12
    assert cfg.n_heads % cfg.n_kv_heads == 0


def test_parse_param_count():
    assert parse_param_count("1.5B") == 1_500_000_000
    assert parse_param_count("250k") == 250_000
    assert parse_param_count(1e6) == 1_000_000


def test_explicit_shape():
    cfg = text_model_config("medium", 259, dim=384, n_layers=5)
    assert (cfg.dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads) == (384, 5, 6, 6)
    assert cfg.hidden_dim == 1024


def test_parse_hf_spec():
    d = parse_hf_spec("hf:wikimedia/wikipedia:20231101.ro@train#text")
    assert d == {"dataset": "wikimedia/wikipedia", "config": "20231101.ro", "split": "train", "text_field": "text"}
    assert parse_hf_spec("hf:roneneldan/TinyStories")["config"] is None


def test_mixed_sources_with_local_hf_builder(tmp_path):
    jl = tmp_path / "d.jsonl"
    jl.write_text("\n".join(json.dumps({"story": f"story {i}"}) for i in range(5)))
    (tmp_path / "c.txt").write_text("plain file")
    hf = {"dataset": "json", "data_files": str(jl), "text_field": "story", "streaming": False}
    docs = list(iter_documents([hf, str(tmp_path / "c.txt"), "raw string"]))
    assert docs == [f"story {i}" for i in range(5)] + ["plain file", "raw string"]
    toks = tokenize_corpus([hf, "raw string"], ByteTokenizer(), max_tokens=20)
    assert len(toks) == 20


def test_check_data_verdicts():
    assert check_data(1e6, "50M").verdict == "far-too-little"
    assert check_data(1e9, "50M").verdict == "good"
    assert check_data(1e9, "50M").ok
    r = check_data(5e8, "50M", max_steps=100000, batch_size=64, seq_len=1024)
    assert r.epochs > 4 and any("epochs" in n for n in r.notes)


def test_check_corpus_and_error_mode(tmp_path):
    (tmp_path / "c.txt").write_text("hello world. " * 100)
    res = check_corpus(str(tmp_path / "c.txt"), params="1M", cache_dir=str(tmp_path / "cache"), verbose=False)
    assert not res.ok
    with pytest.raises(ValueError):
        pretrain_text(str(tmp_path / "c.txt"), dim=64, n_layers=2, seq_len=16, max_steps=1,
                      output_dir=str(tmp_path / "run"), data_check="error", device="cpu", progress=False)


def test_train_text_custom_shape_cli(tmp_path):
    (tmp_path / "c.txt").write_text("hello world. " * 300)
    out = tmp_path / "run"
    assert main(["train-text", "-d", str(tmp_path / "c.txt"), "--dim", "64", "--layers", "2", "--heads", "2",
                 "--seq-len", "32", "--steps", "2", "-b", "4", "--device", "cpu", "--out", str(out)]) == 0
    cfg = json.loads((out / "final" / "config.json").read_text())
    assert (cfg["dim"], cfg["n_layers"], cfg["n_heads"]) == (64, 2, 2)
    assert (out / "data_check.json").exists()
    assert main(["check-data", "-d", str(tmp_path / "c.txt"), "--params", "2M", "--json",
                 "--cache-dir", str(tmp_path / "cache")]) == 2


def test_logo():
    assert LOGO.count("\n") == 2
    assert "v" in banner(color=False)


def test_open_pretrain_model_from_hub(tmp_path, monkeypatch):
    """A Hub repo saved in pretrain format is downloaded and opened (Hub calls mocked)."""
    import shutil

    import huggingface_hub

    from pretrain.hub import is_pretrain_repo, resolve_model_path
    from pretrain.models import PretrainLM, build_text_model, load_model
    from pretrain.tokenizers import ByteTokenizer, load_tokenizer

    repo = tmp_path / "hub" / "someone" / "tiny"
    build_text_model("tiny", vocab_size=259).save_pretrained(repo, tokenizer=ByteTokenizer())

    def fake_download(repo_id, filename, **kw):
        f = tmp_path / "hub" / repo_id / filename
        if not f.exists():
            raise FileNotFoundError(filename)
        return str(f)

    def fake_snapshot(repo_id, **kw):
        dst = tmp_path / "cache" / repo_id
        shutil.copytree(tmp_path / "hub" / repo_id, dst, dirs_exist_ok=True)
        return str(dst)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)

    assert is_pretrain_repo("someone/tiny")
    assert not is_pretrain_repo("someone/missing")
    assert resolve_model_path("someone/missing") is None
    m = load_model("someone/tiny")
    assert isinstance(m, PretrainLM)
    assert isinstance(PretrainLM.from_pretrained("someone/tiny"), PretrainLM)
    assert isinstance(load_tokenizer("someone/tiny"), ByteTokenizer)
    assert main(["generate", "--model", "someone/tiny", "--prompt", "hi", "--max-new-tokens", "3",
                 "--device", "cpu"]) == 0
