"""Sample-distribution evaluation via the optional gradient_moment package."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np
import torch

from discrete_diffusion_lm.config import (
    GenerativeLLMMetricConfig,
    SampleEntropyMetricConfig,
    SampleEvalMetricConfig,
    default_sample_eval_metrics,
)
from discrete_diffusion_lm.methods.base import Method, model_cfg
from discrete_diffusion_lm.tokenizer import EOT_ID, GPT2_VOCAB_SIZE


BatchPair = tuple[np.ndarray, np.ndarray]
MetricRunner = Callable[
    [Iterable[BatchPair], tuple[SampleEvalMetricConfig, ...]],
    Mapping[str, Any],
]


def sanitize_for_reference(
    tokens: torch.Tensor | np.ndarray,
    *,
    vocab_size: int = GPT2_VOCAB_SIZE,
    replacement_id: int = EOT_ID,
) -> np.ndarray:
    """Replace padded/special token ids before feeding a reference LM."""
    if not 0 <= replacement_id < vocab_size:
        raise ValueError("replacement_id must be inside the reference vocabulary")
    arr = (
        tokens.detach().cpu().numpy()
        if isinstance(tokens, torch.Tensor)
        else np.asarray(tokens)
    )
    out = arr.astype(np.int32, copy=True)
    invalid = (out < 0) | (out >= vocab_size)
    out[invalid] = replacement_id
    return out


def sample_eval_batches(
    model: torch.nn.Module,
    method: Method,
    dataset,
    *,
    num_batches: int,
    batch_size: int,
    length: int,
    device: torch.device,
    reference_vocab_size: int = GPT2_VOCAB_SIZE,
    replacement_id: int = EOT_ID,
    sample_kwargs: Mapping[str, Any] | None = None,
) -> Iterable[BatchPair]:
    """Yield generated/data token batches in the format gradient_moment expects."""
    if num_batches <= 0:
        raise ValueError("num_batches must be positive")
    if batch_size <= 0 or batch_size % 2:
        raise ValueError("batch_size must be a positive even number")
    if length <= 1:
        raise ValueError("length must be greater than 1")
    cfg = model_cfg(model)
    if length > cfg.block_size:
        raise ValueError(f"length {length} exceeds model block_size {cfg.block_size}")

    kwargs = dict(sample_kwargs or {})
    was_training = model.training
    model.eval()
    pairs: list[BatchPair] = []
    for _ in range(num_batches):
        samples = method.sample(model, batch_size, length, device, **kwargs)
        data = dataset.get_batch("val", batch_size, device)[:, :length]
        pairs.append(
            (
                sanitize_for_reference(
                    samples,
                    vocab_size=reference_vocab_size,
                    replacement_id=replacement_id,
                ),
                sanitize_for_reference(
                    data,
                    vocab_size=reference_vocab_size,
                    replacement_id=replacement_id,
                ),
            )
        )
    if was_training:
        model.train()
    return pairs


def _load_gradient_moment_tools():
    from gradient_moment import (
        evaluate,
        make_generative_llm_metrics,
        make_sample_entropy_metric,
    )

    def load_reference(name: str, device: torch.device):
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
        model = model.to(device)
        model.eval()
        return model

    def causal_lm_forward(model, batch):
        outputs = model(batch)
        logits = outputs.logits
        nll = torch.nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.size(-1)),
            batch[:, 1:].reshape(-1),
        )
        with torch.no_grad():
            log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
            ent = -(log_probs.exp() * log_probs).sum(-1).mean().detach()
        return nll, ent

    return (
        evaluate,
        load_reference,
        causal_lm_forward,
        make_generative_llm_metrics,
        make_sample_entropy_metric,
    )


def _validate_metric_configs(
    metric_configs: Iterable[SampleEvalMetricConfig],
) -> tuple[SampleEvalMetricConfig, ...]:
    configs = tuple(metric_configs)
    names: set[str] = set()
    for metric_config in configs:
        if not isinstance(
            metric_config,
            (GenerativeLLMMetricConfig, SampleEntropyMetricConfig),
        ):
            raise TypeError(
                f"unknown sample eval metric config: {type(metric_config).__name__}"
            )
        if metric_config.name in names:
            raise ValueError(f"duplicate sample eval metric name: {metric_config.name}")
        names.add(metric_config.name)
    return configs


def _run_gradient_moment_metrics(
    batches: Iterable[BatchPair],
    metric_configs: tuple[SampleEvalMetricConfig, ...],
    device: torch.device,
) -> Mapping[str, Any]:
    (
        evaluate,
        load_reference,
        causal_lm_forward,
        make_generative_llm_metrics,
        make_sample_entropy_metric,
    ) = _load_gradient_moment_tools()

    metrics = []
    for metric_config in metric_configs:
        if isinstance(metric_config, GenerativeLLMMetricConfig):
            ref_model = load_reference(metric_config.reference_model, device)
            metrics.append(
                make_generative_llm_metrics(
                    causal_lm_forward,
                    ref_model,
                    name=metric_config.name,
                )
            )
        elif isinstance(metric_config, SampleEntropyMetricConfig):
            metrics.append(make_sample_entropy_metric(name=metric_config.name))
        else:
            raise TypeError(
                f"unknown sample eval metric config: {type(metric_config).__name__}"
            )

    torch_batches = (
        (
            torch.from_numpy(s).long().to(device),
            torch.from_numpy(d).long().to(device),
        )
        for s, d in batches
    )
    return evaluate(metrics, torch_batches)


def check_sample_eval_available(
    metric_configs: Iterable[SampleEvalMetricConfig] | None = None,
) -> None:
    """Fail fast when the optional sample-eval dependencies are missing."""
    _validate_metric_configs(
        metric_configs if metric_configs is not None else default_sample_eval_metrics()
    )
    _load_gradient_moment_tools()


def run_sample_eval(
    model: torch.nn.Module,
    method: Method,
    dataset,
    *,
    num_batches: int,
    batch_size: int,
    length: int,
    device: torch.device,
    metrics: Iterable[SampleEvalMetricConfig] | None = None,
    sample_kwargs: Mapping[str, Any] | None = None,
    metric_runner: MetricRunner | None = None,
) -> Mapping[str, Any]:
    """Generate samples, pair them with validation blocks, and run gradient_moment."""
    metric_configs = _validate_metric_configs(
        metrics if metrics is not None else default_sample_eval_metrics()
    )
    if not metric_configs:
        raise ValueError("sample eval requires at least one metric")
    if metric_runner is None:
        def runner(batches, configs):
            return _run_gradient_moment_metrics(batches, configs, device)
    else:
        runner = metric_runner
    batches = sample_eval_batches(
        model,
        method,
        dataset,
        num_batches=num_batches,
        batch_size=batch_size,
        length=length,
        device=device,
        sample_kwargs=sample_kwargs,
    )
    return runner(batches, metric_configs)


def _summary(mapping: Mapping[str, Any], *keys: str) -> Mapping[str, Any] | None:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, Mapping) and "mean" in value:
            return value
    return None


def _fmt(value: Mapping[str, Any]) -> str:
    mean = float(value["mean"])
    stderr = value.get("stderr")
    if isinstance(stderr, (int, float, np.floating)):
        return f"{mean:.4g}+/-{float(stderr):.2g}"
    return f"{mean:.4g}"


def _format_with_prefix(prefix: str, label: str, value: Mapping[str, Any]) -> str:
    return f"{prefix}{label} {_fmt(value)}"


def _format_generative_llm_result(name: str, result: Mapping[str, Any]) -> list[str]:
    prefix = "" if name == "generative_llm_metrics" else f"{name}."
    parts: list[str] = []
    for label, keys in (
        ("centered_gm", ("centered_gm",)),
        ("ce_samples", ("generative_ce_samples",)),
        ("ce_data", ("generative_ce_data",)),
        ("ppl_samples", ("generative_ppl_samples",)),
        ("ppl_data", ("generative_ppl_data",)),
        ("ref_h_samples", ("generative_entropy_samples",)),
        ("ref_h_data", ("generative_entropy_data",)),
    ):
        value = _summary(result, *keys)
        if value is not None:
            parts.append(_format_with_prefix(prefix, label, value))
    return parts


def _format_sample_entropy_result(name: str, result: Mapping[str, Any]) -> list[str]:
    prefix = "" if name == "sample_entropy" else f"{name}."
    parts: list[str] = []
    samples = _summary(result, "samples")
    data = _summary(result, "data")
    if samples is not None:
        parts.append(_format_with_prefix(prefix, "tok_h_samples", samples))
    if data is not None:
        parts.append(_format_with_prefix(prefix, "tok_h_data", data))
    return parts


def format_sample_eval_results(results: Mapping[str, Any]) -> str:
    """Compact one-line summary for the training log."""
    parts: list[str] = []
    for name, result in results.items():
        if not isinstance(result, Mapping):
            continue
        if _summary(result, "centered_gm") is not None:
            parts.extend(_format_generative_llm_result(name, result))
        elif _summary(result, "samples") is not None or _summary(result, "data") is not None:
            parts.extend(_format_sample_entropy_result(name, result))

    return "sample eval: " + (" | ".join(parts) if parts else repr(results))
