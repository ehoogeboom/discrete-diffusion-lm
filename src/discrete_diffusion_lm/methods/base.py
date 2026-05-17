"""Training method interface.

A method owns three things:
- how to adapt the `ModelConfig` (e.g. flip `causal`, `time_cond`, expand vocab),
- the training loss given a batch of clean token ids,
- a sampling routine.

Keeping these separate from the backbone is what lets a single `TransformerLM`
serve AR and masked-diffusion training.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F

from discrete_diffusion_lm.config import ModelConfig


def filter_logits(
    logits: torch.Tensor,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Apply top-k then top-p (nucleus) filtering, masking dropped ids to -inf."""
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
        logits = logits.masked_fill(logits < v[..., -1:], -float("inf"))
    if top_p is not None:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cum_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
        logits = torch.empty_like(logits).scatter(-1, sorted_idx, sorted_logits)
    return logits


def model_cfg(model: torch.nn.Module) -> ModelConfig:
    """Unwrap DDP / torch.compile to reach the TransformerLM's ModelConfig."""
    m = model
    while hasattr(m, "module"):  # DDP
        m = m.module
    if hasattr(m, "_orig_mod"):  # torch.compile
        m = m._orig_mod
    return m.cfg


@dataclass
class LossOutput:
    loss: torch.Tensor                  # scalar, used for .backward()
    log: dict[str, float]               # metrics to log (e.g. {"nll": ..., "ppl": ...})


class Method(Protocol):
    name: str

    def adjust_model_config(self, cfg: ModelConfig) -> ModelConfig: ...

    def loss(self, model: torch.nn.Module, batch: torch.Tensor) -> LossOutput: ...

    def sample(
        self,
        model: torch.nn.Module,
        num_samples: int,
        length: int,
        device: torch.device,
        **kwargs,
    ) -> torch.Tensor: ...
