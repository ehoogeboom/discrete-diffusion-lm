"""Autoregressive next-token prediction (GPT-style cross-entropy)."""
from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn.functional as F

from discrete_diffusion_lm.config import ModelConfig
from discrete_diffusion_lm.methods.base import LossOutput, filter_logits


class AR:
    name = "ar"

    def adjust_model_config(self, cfg: ModelConfig) -> ModelConfig:
        return replace(cfg, causal=True, time_cond=False)

    def loss(self, model: torch.nn.Module, batch: torch.Tensor) -> LossOutput:
        x, y = batch[:, :-1], batch[:, 1:]
        logits = model(x)
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        return LossOutput(
            loss=nll,
            log={"nll": nll.item(), "ppl": math.exp(min(nll.item(), 20.0))},
        )

    @torch.no_grad()
    def sample(
        self,
        model: torch.nn.Module,
        num_samples: int,
        length: int,
        device: torch.device,
        prompt: torch.Tensor | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> torch.Tensor:
        model.eval()
        if prompt is None:
            prompt = torch.zeros(num_samples, 1, dtype=torch.long, device=device)
        idx = prompt
        block_size = model.cfg.block_size
        for _ in range(length - idx.size(1)):
            idx_cond = idx if idx.size(1) <= block_size else idx[:, -block_size:]
            logits = model(idx_cond)[:, -1, :] / temperature
            logits = filter_logits(logits, top_k=top_k, top_p=top_p)
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, 1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
