import math

import torch

from discrete_diffusion_lm.config import ModelConfig
from discrete_diffusion_lm.model import TransformerLM
from discrete_diffusion_lm.methods import build


def _tiny_model_and_method():
    method = build("ar")
    cfg = method.adjust_model_config(
        ModelConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32)
    )
    return TransformerLM(cfg), method, cfg


def test_ar_loss_runs_and_is_finite():
    torch.manual_seed(0)
    model, method, cfg = _tiny_model_and_method()
    batch = torch.randint(0, cfg.vocab_size, (4, cfg.block_size + 1))
    out = method.loss(model, batch)
    assert torch.isfinite(out.loss)
    assert "ppl" in out.log


def test_ar_loss_close_to_log_vocab_at_init():
    """Cross-entropy on random tokens with an untrained model is ~log(vocab_size)."""
    torch.manual_seed(0)
    model, method, cfg = _tiny_model_and_method()
    batch = torch.randint(0, cfg.vocab_size, (32, cfg.block_size + 1))
    nll = method.loss(model, batch).loss.item()
    expected = math.log(cfg.vocab_size)
    assert abs(nll - expected) < 0.5, f"nll {nll:.3f} vs log(V) {expected:.3f}"


def test_ar_sample_shape():
    torch.manual_seed(0)
    model, method, cfg = _tiny_model_and_method()
    samples = method.sample(model, num_samples=2, length=8, device=torch.device("cpu"))
    assert samples.shape == (2, 8)
    assert samples.dtype == torch.long


def test_ar_sample_top_p_runs():
    torch.manual_seed(0)
    model, method, cfg = _tiny_model_and_method()
    samples = method.sample(
        model, num_samples=2, length=8, device=torch.device("cpu"), top_p=0.9
    )
    assert samples.shape == (2, 8)


def test_ar_sample_top_p_one_matches_unfiltered():
    """top_p=1.0 keeps the full distribution, so output should match no-filter."""
    torch.manual_seed(0)
    model, method, cfg = _tiny_model_and_method()
    g = torch.Generator(device="cpu")

    g.manual_seed(123)
    torch.manual_seed(123)
    a = method.sample(model, num_samples=2, length=8, device=torch.device("cpu"))

    torch.manual_seed(123)
    b = method.sample(
        model, num_samples=2, length=8, device=torch.device("cpu"), top_p=1.0
    )
    assert torch.equal(a, b)


def test_ar_method_adapts_model_config():
    method = build("ar")
    cfg = method.adjust_model_config(ModelConfig(causal=False, time_cond=True))
    assert cfg.causal is True
    assert cfg.time_cond is False
