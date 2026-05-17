"""Masked discrete diffusion (MD4-style).

Reference: Shi et al., "Simplified and Generalized Masked Diffusion for
Discrete Data", NeurIPS 2024.

Linear schedule alpha_t = 1 - t; the per-token mask probability is t. The loss
is the per-token NELBO upper bound

    L = E_t [(1/t) * sum_l 1[masked_l] * (-log p(x_0^l | x_t, t))] / L,

which is just weighted cross-entropy on the masked positions. The mask token is
placed at id `vocab_size - 1` so the same convention works for the OWT config
(50304-vocab with a slot to spare) and the tiny debug config.
"""
from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn.functional as F

from discrete_diffusion_lm.config import ModelConfig
from discrete_diffusion_lm.methods.base import LossOutput, filter_logits, model_cfg


class MaskedDiffusion:
    name = "md"

    def __init__(self, t_eps: float = 1e-3):
        self.t_eps = t_eps

    def adjust_model_config(self, cfg: ModelConfig) -> ModelConfig:
        return replace(cfg, causal=False, time_cond=True)

    @staticmethod
    def mask_id(cfg: ModelConfig) -> int:
        return cfg.vocab_size - 1

    def loss(self, model: torch.nn.Module, batch: torch.Tensor) -> LossOutput:
        cfg = model_cfg(model)
        V = cfg.vocab_size
        M = self.mask_id(cfg)
        # The data loader returns block_size+1 tokens so AR can split x/y.
        batch = batch[:, : cfg.block_size]
        B, L = batch.shape
        device = batch.device

        t = torch.rand(B, device=device).clamp(self.t_eps, 1 - self.t_eps)
        mask = torch.rand(B, L, device=device) < t.unsqueeze(1)
        z_t = torch.where(mask, torch.full_like(batch, M), batch)

        logits = model(z_t, time=t)
        nll = F.cross_entropy(
            logits.reshape(-1, V), batch.reshape(-1), reduction="none"
        ).view(B, L)

        per_example = (mask.float() * nll).sum(dim=-1) / t
        loss = per_example.mean() / L
        val = loss.item()
        return LossOutput(
            loss=loss,
            log={"nll": val, "ppl": math.exp(min(val, 20.0))},
        )

    @torch.no_grad()
    def sample(
        self,
        model: torch.nn.Module,
        num_samples: int,
        length: int,
        device: torch.device,
        num_steps: int = 128,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        **_,
    ) -> torch.Tensor:
        model.eval()
        cfg = model_cfg(model)
        V = cfg.vocab_size
        M = self.mask_id(cfg)
        z = torch.full((num_samples, length), M, device=device, dtype=torch.long)
        ts = torch.linspace(1.0, 0.0, num_steps + 1, device=device)

        for i in range(num_steps):
            if not (z == M).any():
                break
            t = ts[i].item()
            s = ts[i + 1].item()
            time = torch.full((num_samples,), t, device=device)
            logits = model(z, time=time)
            logits[..., M] = -float("inf")  # never resample to MASK
            if temperature != 1.0:
                logits = logits / temperature
            logits = filter_logits(logits, top_k=top_k, top_p=top_p)
            gumbel = -torch.log(-torch.log(torch.rand_like(logits).clamp_min(1e-9)) + 1e-9)
            sampled = (logits + gumbel).argmax(dim=-1)

            p_unmask = (t - s) / max(t, 1e-9)
            unmask = (torch.rand_like(z, dtype=torch.float) < p_unmask) & (z == M)
            z = torch.where(unmask, sampled, z)

        if (z == M).any():
            time = torch.full((num_samples,), ts[-1].item(), device=device)
            logits = model(z, time=time)
            logits[..., M] = -float("inf")
            logits = filter_logits(logits, top_k=top_k, top_p=top_p)
            gumbel = -torch.log(-torch.log(torch.rand_like(logits).clamp_min(1e-9)) + 1e-9)
            sampled = (logits + gumbel).argmax(dim=-1)
            z = torch.where(z == M, sampled, z)
        return z
