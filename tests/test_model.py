import pytest
import torch

from discrete_diffusion_lm.config import ModelConfig
from discrete_diffusion_lm.model import TransformerLM


def _tiny(**updates) -> ModelConfig:
    base = dict(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    base.update(updates)
    return ModelConfig(**base)


def test_forward_shape_ar():
    cfg = _tiny()
    model = TransformerLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (3, cfg.block_size))
    logits = model(x)
    assert logits.shape == (3, cfg.block_size, cfg.vocab_size)


def test_forward_shape_time_conditioned():
    cfg = _tiny(causal=False, time_cond=True)
    model = TransformerLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (3, cfg.block_size))
    t = torch.rand(3)
    logits = model(x, time=t)
    assert logits.shape == (3, cfg.block_size, cfg.vocab_size)


def test_time_required_iff_time_cond():
    cfg_ar = _tiny()
    cfg_diff = _tiny(causal=False, time_cond=True)
    x = torch.randint(0, cfg_ar.vocab_size, (2, cfg_ar.block_size))
    with pytest.raises(AssertionError):
        TransformerLM(cfg_ar)(x, time=torch.rand(2))
    with pytest.raises(AssertionError):
        TransformerLM(cfg_diff)(x)


def test_causal_attention_blocks_future():
    """Changing a token at position T must not change logits at positions < T (in eval mode)."""
    cfg = _tiny()
    torch.manual_seed(0)
    model = TransformerLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, cfg.block_size))
    logits_a = model(x)
    x2 = x.clone()
    x2[0, -1] = (x2[0, -1] + 1) % cfg.vocab_size
    logits_b = model(x2)
    assert torch.allclose(logits_a[:, :-1], logits_b[:, :-1], atol=1e-6)


def test_weight_tying():
    cfg = _tiny()
    model = TransformerLM(cfg)
    assert model.head.weight.data_ptr() == model.tok_emb.weight.data_ptr()
