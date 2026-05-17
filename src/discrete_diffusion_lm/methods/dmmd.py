"""Masked Discrete Moment Matching Distillation (D-MMD).

Reference: Hoogeboom, Ruhe, Heek, Mensink, Salimans, "Beyond Single Tokens:
Distilling Discrete Diffusion Models via Discrete MMD", arXiv:2603.20155, 2026.

Distills a masked-diffusion teacher into a few-step generator (student) via an
alternating min-max optimization with an auxiliary network that tracks the
student's induced distribution. Specialized to masked diffusion: the generator
loss simplifies to a delta-of-log-probabilities update (Eq 11 in the paper).
"""
from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from discrete_diffusion_lm.config import ModelConfig
from discrete_diffusion_lm.methods.base import LossOutput, filter_logits, model_cfg


def _sample_noise(B: int, cfg: ModelConfig, device: torch.device) -> torch.Tensor:
    return torch.randn(B, cfg.noise_dim, device=device)


def _diffuse_mask(batch: torch.Tensor, t: torch.Tensor, mask_id: int) -> torch.Tensor:
    """Masked forward process: independently mask each token with probability t (per-row)."""
    mask = torch.rand_like(batch, dtype=torch.float) < t.unsqueeze(1)
    return torch.where(mask, torch.full_like(batch, mask_id), batch)


def _posterior_sample(
    x: torch.Tensor,
    z_t: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
    mask_id: int,
) -> torch.Tensor:
    """Sample z_s ~ q(z_s | z_t, x) for masked diffusion (Eq 4 specialized).

    Non-mask positions stay; masked positions stay masked w.p. s/t, else unmask to x.
    """
    p_stay = (s / t.clamp_min(1e-9)).unsqueeze(1)
    stay_masked = torch.rand_like(z_t, dtype=torch.float) < p_stay
    unmasked_value = torch.where(stay_masked, torch.full_like(z_t, mask_id), x)
    return torch.where(z_t == mask_id, unmasked_value, z_t)


def _correct_teacher_logits(
    logits: torch.Tensor,
    temperature: float,
    top_p: float | None,
    top_p_delta: float,
) -> torch.Tensor:
    """§3.3: scale by 1/τ, and for top-p dynamically lower masked-out logits by Δ
    (instead of -inf, which spikes gradients through softmax)."""
    if temperature != 1.0:
        logits = logits / temperature
    if top_p is None:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    cum = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    remove = cum > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    mask_sorted = remove.float()
    mask = torch.empty_like(mask_sorted).scatter(-1, sorted_idx, mask_sorted)
    return logits - mask * top_p_delta


class DMMD:
    name = "dmmd"

    def __init__(
        self,
        teacher_temperature: float = 1.0,
        teacher_top_p: float | None = None,
        top_p_delta: float = 2.0,
        aux_uses_soft_target: bool = True,
        aux_teacher_term: bool = True,
        t_eps: float = 1e-3,
        k: int = 16,
    ):
        self.teacher_temperature = teacher_temperature
        self.teacher_top_p = teacher_top_p
        self.top_p_delta = top_p_delta
        self.aux_uses_soft_target = aux_uses_soft_target
        self.aux_teacher_term = aux_teacher_term
        self.t_eps = t_eps
        self.k = k

    def adjust_model_config(self, cfg: ModelConfig) -> ModelConfig:
        return replace(cfg, causal=False, time_cond=True, noise_cond=True)

    @staticmethod
    def mask_id(cfg: ModelConfig) -> int:
        return cfg.vocab_size - 1

    def _sample_times(self, B: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Alg 1: s ~ U(0,1), δ_t ~ U(0, 1/k), t = min(1, s + δ_t)."""
        s = torch.rand(B, device=device).clamp(self.t_eps, 1.0 - self.t_eps)
        dt = torch.rand(B, device=device) * (1.0 / self.k)
        t = (s + dt).clamp_max(1.0 - self.t_eps)
        return s, t

    def _frozen_forward(self, model, z_s, s, eps_or_none):
        cfg = model_cfg(model)
        if cfg.noise_cond:
            assert eps_or_none is not None
            return model(z_s, time=s, noise=eps_or_none)
        return model(z_s, time=s)

    def _build_zs(self, student, batch, mask_id):
        """Shared sampling path: produce (p_eta, z_s, s, eps, x_hard, L) used by both losses."""
        cfg = model_cfg(student)
        batch = batch[:, : cfg.block_size]
        B, L = batch.shape
        device = batch.device

        s, t = self._sample_times(B, device)
        z_t = _diffuse_mask(batch, t, mask_id)
        eps = _sample_noise(B, cfg, device)

        student_logits = student(z_t, time=t, noise=eps)
        p_eta = F.softmax(student_logits, dim=-1)

        # Gumbel-max hard sample (matches masked.py style); always no-grad.
        sg_logits = student_logits.detach()
        gumbel = -torch.log(-torch.log(torch.rand_like(sg_logits).clamp_min(1e-9)) + 1e-9)
        x_hard = (sg_logits + gumbel).argmax(dim=-1)
        z_s = _posterior_sample(x_hard, z_t, s, t, mask_id)
        return p_eta, z_s, s, eps, x_hard, L

    def loss_gen(
        self,
        student: nn.Module,
        teacher: nn.Module,
        aux: nn.Module,
        batch: torch.Tensor,
    ) -> LossOutput:
        cfg = model_cfg(student)
        M = self.mask_id(cfg)
        p_eta, z_s, s, eps, _, L = self._build_zs(student, batch, M)

        with torch.no_grad():
            teacher_logits = self._frozen_forward(teacher, z_s, s, None)
            teacher_logits = _correct_teacher_logits(
                teacher_logits, self.teacher_temperature, self.teacher_top_p, self.top_p_delta
            )
            aux_logits = self._frozen_forward(aux, z_s, s, eps)
            logp_teacher = F.log_softmax(teacher_logits, dim=-1)
            logp_aux = F.log_softmax(aux_logits, dim=-1)
            delta = logp_teacher - logp_aux

        per_token = -(p_eta * delta).sum(dim=-1)
        masked = (z_s == M).float()

        def _reduce(per_token_term: torch.Tensor) -> torch.Tensor:
            return ((masked * per_token_term).sum(dim=-1) / s).mean() / L

        loss = _reduce(per_token)
        with torch.no_grad():
            xent_teacher = _reduce(-(p_eta * logp_teacher).sum(dim=-1))
            xent_aux = _reduce(-(p_eta * logp_aux).sum(dim=-1))
            p_teacher = logp_teacher.exp()
            kl_teacher_aux = _reduce((p_teacher * (logp_teacher - logp_aux)).sum(dim=-1))
        log = {
            "gen_loss": loss.item(),
            "gen_ce_teacher": xent_teacher.item(),  # student-aligned CE vs teacher (generator wants this low)
            "gen_ce_aux": xent_aux.item(),          # student-aligned CE vs critic (generator wants this high)
            "kl_teacher_aux": kl_teacher_aux.item(),  # ≈0 at init (both copied from teacher); grows as critic tracks student
        }
        return LossOutput(loss=loss, log=log)

    def loss_aux(
        self,
        student: nn.Module,
        teacher: nn.Module,
        aux: nn.Module,
        batch: torch.Tensor,
    ) -> LossOutput:
        cfg = model_cfg(student)
        M = self.mask_id(cfg)
        # Student/teacher are frozen targets for the aux update; only aux gets gradients.
        with torch.no_grad():
            p_eta, z_s, s, eps, x_hard, L = self._build_zs(student, batch, M)
            teacher_logits = self._frozen_forward(teacher, z_s, s, None)
            teacher_logits = _correct_teacher_logits(
                teacher_logits, self.teacher_temperature, self.teacher_top_p, self.top_p_delta
            )
            p_theta = F.softmax(teacher_logits, dim=-1)
            target = p_eta if self.aux_uses_soft_target else F.one_hot(x_hard, cfg.vocab_size).float()

        aux_logits = self._frozen_forward(aux, z_s, s, eps)
        logp_phi = F.log_softmax(aux_logits, dim=-1)
        ce_target = -(target * logp_phi).sum(dim=-1)
        ce_teacher = -(p_theta * logp_phi).sum(dim=-1)

        masked = (z_s == M).float()

        def _reduce(per_token_term: torch.Tensor) -> torch.Tensor:
            return ((masked * per_token_term).sum(dim=-1) / s).mean() / L

        loss_target = _reduce(ce_target)
        loss_teacher = _reduce(ce_teacher)
        loss = loss_target + loss_teacher if self.aux_teacher_term else loss_target
        log = {
            "aux_loss": loss.item(),
            "aux_ce_target": loss_target.item(),    # critic CE vs student soft/hard sample
            "aux_ce_teacher": loss_teacher.item(),  # critic CE vs teacher distribution (logged either way)
        }
        return LossOutput(loss=loss, log=log)

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        num_samples: int,
        length: int,
        device: torch.device,
        num_steps: int | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        **_,
    ) -> torch.Tensor:
        """Few-step student sampler: at each step, predict, hard-sample, posterior-step."""
        model.eval()
        cfg = model_cfg(model)
        M = self.mask_id(cfg)
        k = num_steps if num_steps is not None else self.k

        z = torch.full((num_samples, length), M, device=device, dtype=torch.long)
        ts = torch.linspace(1.0, 0.0, k + 1, device=device)
        for i in range(k):
            t = ts[i].expand(num_samples)
            s = ts[i + 1].expand(num_samples)
            eps = _sample_noise(num_samples, cfg, device) if cfg.noise_cond else None
            logits = model(z, time=t, noise=eps)
            logits[..., M] = -float("inf")
            if temperature != 1.0:
                logits = logits / temperature
            logits = filter_logits(logits, top_k=top_k, top_p=top_p)
            gumbel = -torch.log(-torch.log(torch.rand_like(logits).clamp_min(1e-9)) + 1e-9)
            x_hard = (logits + gumbel).argmax(dim=-1)
            z = _posterior_sample(x_hard, z, s, t, M)
        return z
