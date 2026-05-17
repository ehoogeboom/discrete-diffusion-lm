from dataclasses import replace

import pytest
import torch

from discrete_diffusion_lm.config import ModelConfig
from discrete_diffusion_lm.methods import build
from discrete_diffusion_lm.methods.dmmd import DMMD
from discrete_diffusion_lm.model import TransformerLM


def _tiny_models(noise_dim: int = 8):
    """Build tiny teacher (no noise) + student/aux (with noise) sharing teacher weights."""
    method = DMMD(k=4)
    base = ModelConfig(
        vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32, noise_dim=noise_dim
    )
    teacher_cfg = replace(base, causal=False, time_cond=True)
    student_cfg = method.adjust_model_config(base)

    torch.manual_seed(0)
    teacher = TransformerLM(teacher_cfg).eval().requires_grad_(False)
    student = TransformerLM(student_cfg)
    aux = TransformerLM(student_cfg)
    # Init student/aux from the teacher's overlapping weights (noise_proj stays fresh).
    missing, unexpected = student.load_state_dict(teacher.state_dict(), strict=False)
    assert all(k.startswith("noise_proj.") for k in missing), missing
    assert not unexpected, unexpected
    aux.load_state_dict(teacher.state_dict(), strict=False)
    return method, teacher, student, aux, student_cfg


def _tiny_batch(cfg: ModelConfig, batch_size: int = 4) -> torch.Tensor:
    # Exclude MASK id (last token) from the data; mirrors test_masked_diffusion.
    return torch.randint(0, cfg.vocab_size - 1, (batch_size, cfg.block_size + 1))


def test_loss_gen_is_finite():
    method, teacher, student, aux, cfg = _tiny_models()
    batch = _tiny_batch(cfg)
    out = method.loss_gen(student, teacher, aux, batch)
    assert torch.isfinite(out.loss)
    assert "gen_loss" in out.log


def test_loss_aux_is_finite():
    method, teacher, student, aux, cfg = _tiny_models()
    batch = _tiny_batch(cfg)
    out = method.loss_aux(student, teacher, aux, batch)
    assert torch.isfinite(out.loss)
    assert "aux_loss" in out.log


def test_loss_gen_only_grads_student():
    method, teacher, student, aux, cfg = _tiny_models()
    batch = _tiny_batch(cfg)
    method.loss_gen(student, teacher, aux, batch).loss.backward()
    has_grad = lambda m: any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
    assert has_grad(student)
    assert not has_grad(aux)
    assert not has_grad(teacher)


def test_loss_aux_only_grads_aux():
    method, teacher, student, aux, cfg = _tiny_models()
    batch = _tiny_batch(cfg)
    method.loss_aux(student, teacher, aux, batch).loss.backward()
    has_grad = lambda m: any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
    assert has_grad(aux)
    assert not has_grad(student)
    assert not has_grad(teacher)


def test_sample_shape_no_mask():
    method, _, student, _, cfg = _tiny_models()
    samples = method.sample(
        student, num_samples=3, length=cfg.block_size, device=torch.device("cpu"), num_steps=4
    )
    assert samples.shape == (3, cfg.block_size)
    assert samples.dtype == torch.long
    assert (samples != DMMD.mask_id(cfg)).all()


def test_build_returns_dmmd():
    assert build("dmmd").name == "dmmd"


def test_method_adjusts_model_config():
    cfg = DMMD().adjust_model_config(ModelConfig(causal=True, time_cond=False, noise_cond=False))
    assert cfg.causal is False
    assert cfg.time_cond is True
    assert cfg.noise_cond is True


def test_teacher_top_p_correction_does_not_explode():
    method = DMMD(teacher_top_p=0.5, top_p_delta=2.0)
    logits = torch.randn(2, 4, 16)
    from discrete_diffusion_lm.methods.dmmd import _correct_teacher_logits

    corrected = _correct_teacher_logits(logits, 1.0, 0.5, 2.0)
    assert torch.isfinite(corrected).all()
    assert (corrected <= logits + 1e-6).all()  # only ever lowers logits


@pytest.mark.parametrize("top_p", [None, 0.8])
def test_sample_with_top_p_runs(top_p):
    method, _, student, _, cfg = _tiny_models()
    samples = method.sample(
        student,
        num_samples=2,
        length=cfg.block_size,
        device=torch.device("cpu"),
        num_steps=4,
        top_p=top_p,
    )
    assert samples.shape == (2, cfg.block_size)
    assert (samples != DMMD.mask_id(cfg)).all()
