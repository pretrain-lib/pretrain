import torch

from pretrain.models import (
    PretrainLM,
    TextToImageModel,
    build_image_model,
    build_text_model,
    load_model,
    text_config,
)


def tiny_lm(vocab=300, **kw):
    torch.manual_seed(0)
    return build_text_model("tiny", vocab_size=vocab, **kw)


def test_param_count_matches_config():
    m = tiny_lm()
    assert m.num_parameters() == m.config.num_params()
    cfg = text_config("medium", vocab_size=32000)
    assert 2.5e8 < cfg.num_params() < 4e8


def test_forward_backward_checkpointing():
    m = tiny_lm()
    ids = torch.randint(0, 300, (2, 32))
    m.gradient_checkpointing_enable()
    out = m(ids, labels=ids)
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert m.embed_tokens.weight.grad is not None


def test_kv_cache_matches_full_forward():
    m = tiny_lm().eval()
    ids = torch.randint(0, 300, (2, 12))
    full = m(ids)["logits"]
    out = m(ids[:, :8], past_key_values=[(None, None)] * len(m.layers), use_cache=True)
    step = m(ids[:, 8:9], past_key_values=out["past_key_values"], use_cache=True)
    assert torch.allclose(step["logits"][:, -1], full[:, 8], atol=1e-4)


def test_generate_greedy_deterministic():
    m = tiny_lm().eval()
    ids = torch.randint(0, 300, (1, 4))
    a = m.generate(ids, max_new_tokens=10, temperature=0)
    b = m.generate(ids, max_new_tokens=10, temperature=0)
    assert a.shape == (1, 14) and torch.equal(a, b)


def test_hf_llama_equivalence():
    m = tiny_lm(n_kv_heads=2).eval()
    ids = torch.randint(0, 300, (2, 16))
    hf = m.to_hf().eval()
    assert torch.allclose(m(ids)["logits"], hf(ids).logits, atol=1e-4)
    back = PretrainLM.from_hf(hf).eval()
    assert torch.allclose(back(ids)["logits"], m(ids)["logits"], atol=1e-5)


def test_save_load(tmp_path):
    m = tiny_lm().eval()
    m.save_pretrained(tmp_path / "lm")
    m2 = load_model(tmp_path / "lm")
    ids = torch.randint(0, 300, (1, 8))
    assert torch.equal(m(ids)["logits"], m2(ids)["logits"])


def test_padding_mask_no_nan():
    m = tiny_lm().eval()
    ids = torch.randint(0, 300, (2, 8))
    mask = torch.ones(2, 8, dtype=torch.long)
    mask[1, 5:] = 0
    out = m(ids, attention_mask=mask)["logits"]
    assert torch.isfinite(out).all()


def test_image_model_train_generate_save(tmp_path):
    torch.manual_seed(0)
    m = build_image_model("tiny")
    x = torch.rand(2, 3, 32, 32) * 2 - 1
    loss = m.training_loss(x, ["a red square", "a blue circle"])
    loss.backward()
    assert torch.isfinite(loss)
    imgs = m.generate(["a red square"], num_inference_steps=2, progress=False, seed=0)
    assert imgs[0].size == (32, 32)
    m.save_pretrained(tmp_path / "img")
    m2 = load_model(tmp_path / "img")
    assert isinstance(m2, TextToImageModel)
    a = m.generate("x", num_inference_steps=2, progress=False, seed=1, output_type="pt")
    b = m2.generate("x", num_inference_steps=2, progress=False, seed=1, output_type="pt")
    assert torch.allclose(a, b, atol=1e-5)


def test_image_v_prediction():
    m = build_image_model("tiny", prediction_type="v_prediction")
    x = torch.rand(1, 3, 32, 32) * 2 - 1
    assert torch.isfinite(m.training_loss(x, ["v"], snr_gamma=5.0))
