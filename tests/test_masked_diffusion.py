import math

import pytest
import torch

from discrete_diffusion_lm.config import ModelConfig
from discrete_diffusion_lm.model import TransformerLM
from discrete_diffusion_lm.methods import build
from discrete_diffusion_lm.methods.masked import MaskedDiffusion


@pytest.fixture
def tiny_model_and_method(request):
    method = build(request.param)
    cfg = method.adjust_model_config(
        ModelConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32)
    )
    torch.manual_seed(0)
    return TransformerLM(cfg), method, cfg


@pytest.mark.parametrize("tiny_model_and_method", ["md"], indirect=True)
def test_loss_is_finite(tiny_model_and_method):
    model, method, cfg = tiny_model_and_method
    batch = torch.randint(0, cfg.vocab_size - 1, (4, cfg.block_size))  # exclude MASK id
    out = method.loss(model, batch)
    assert torch.isfinite(out.loss)


@pytest.mark.parametrize("tiny_model_and_method", ["md"], indirect=True)
def test_loss_close_to_log_vocab_at_init(tiny_model_and_method):
    """At init, per-token NELBO is roughly log(V)."""
    model, method, cfg = tiny_model_and_method
    torch.manual_seed(0)
    # Average over a few t-samples to reduce variance from the 1/t weighting.
    nlls = []
    for _ in range(8):
        batch = torch.randint(0, cfg.vocab_size - 1, (32, cfg.block_size))
        nlls.append(method.loss(model, batch).loss.item())
    mean_nll = sum(nlls) / len(nlls)
    expected = math.log(cfg.vocab_size)
    assert abs(mean_nll - expected) < 1.0, f"nll {mean_nll:.3f} vs log(V) {expected:.3f}"


@pytest.mark.parametrize("tiny_model_and_method", ["md"], indirect=True)
def test_sample_shape(tiny_model_and_method):
    model, method, _ = tiny_model_and_method
    out = method.sample(
        model,
        num_samples=3,
        length=8,
        device=torch.device("cpu"),
        num_steps=16,
    )
    assert out.shape == (3, 8)
    assert out.dtype == torch.long


def test_md_samples_contain_no_mask_token():
    method = build("md")
    cfg = method.adjust_model_config(
        ModelConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32)
    )
    torch.manual_seed(0)
    model = TransformerLM(cfg)
    samples = method.sample(
        model,
        num_samples=4,
        length=cfg.block_size,
        device=torch.device("cpu"),
        num_steps=8,
    )
    assert (samples != MaskedDiffusion.mask_id(cfg)).all()


def test_md_sample_top_p_runs():
    method = build("md")
    cfg = method.adjust_model_config(
        ModelConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32)
    )
    torch.manual_seed(0)
    model = TransformerLM(cfg)
    samples = method.sample(
        model,
        num_samples=2,
        length=8,
        device=torch.device("cpu"),
        num_steps=8,
        top_p=0.9,
    )
    assert samples.shape == (2, 8)
    assert (samples != MaskedDiffusion.mask_id(cfg)).all()


def test_md_method_sets_bidirectional_and_time_cond():
    cfg = build("md").adjust_model_config(ModelConfig(causal=True, time_cond=False))
    assert cfg.causal is False
    assert cfg.time_cond is True
