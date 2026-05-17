import numpy as np
import pytest
import torch

from discrete_diffusion_lm.config import (
    GenerativeLLMMetricConfig,
    ModelConfig,
    SampleEntropyMetricConfig,
)
from discrete_diffusion_lm.data import RandomTokenDataset
from discrete_diffusion_lm.model import TransformerLM
from discrete_diffusion_lm.methods import build
from discrete_diffusion_lm.sample_eval import (
    format_sample_eval_results,
    run_sample_eval,
    sample_eval_batches,
    sanitize_for_reference,
)


def _tiny_model_and_method():
    method = build("ar")
    cfg = method.adjust_model_config(
        ModelConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32)
    )
    return TransformerLM(cfg), method, cfg


def test_sanitize_for_reference_replaces_invalid_ids():
    tokens = torch.tensor([[0, 31, 32, -1]])
    out = sanitize_for_reference(tokens, vocab_size=32, replacement_id=7)
    np.testing.assert_array_equal(out, np.array([[0, 31, 7, 7]], dtype=np.int32))


def test_sample_eval_batches_are_even_and_sanitized():
    model, _, _ = _tiny_model_and_method()

    class ToyMethod:
        name = "toy"

        def sample(self, model, num_samples, length, device, **kwargs):
            row = torch.tensor([0, 31, 32, 63], device=device)
            return row.unsqueeze(0).repeat(num_samples, 1)

    class Dataset:
        def get_batch(self, split, batch_size, device):
            row = torch.tensor([1, 32, 2, 63, 3], device=device)
            return row.unsqueeze(0).repeat(batch_size, 1)

    pairs = list(
        sample_eval_batches(
            model,
            ToyMethod(),
            Dataset(),
            num_batches=1,
            batch_size=2,
            length=4,
            device=torch.device("cpu"),
            reference_vocab_size=32,
            replacement_id=7,
        )
    )
    samples, data = pairs[0]
    np.testing.assert_array_equal(samples[0], np.array([0, 31, 7, 7], dtype=np.int32))
    np.testing.assert_array_equal(data[0], np.array([1, 7, 2, 7], dtype=np.int32))

    with pytest.raises(ValueError, match="even"):
        list(
            sample_eval_batches(
                model,
                ToyMethod(),
                Dataset(),
                num_batches=1,
                batch_size=3,
                length=4,
                device=torch.device("cpu"),
            )
        )


def test_run_sample_eval_uses_runner_and_restores_training_mode():
    torch.manual_seed(0)
    model, method, cfg = _tiny_model_and_method()
    model.train()
    dataset = RandomTokenDataset(cfg.vocab_size, cfg.block_size, seed=1)
    seen = {}

    def runner(batches, metric_configs):
        pairs = list(batches)
        seen["metric_configs"] = metric_configs
        seen["num_pairs"] = len(pairs)
        for samples, data in pairs:
            assert samples.shape == (4, 8)
            assert data.shape == (4, 8)
            assert samples.dtype == np.int32
            assert data.dtype == np.int32
        return {"generative_llm_metrics": {"centered_gm": {"mean": 1.0, "stderr": 0.1, "n": 2}}}

    results = run_sample_eval(
        model,
        method,
        dataset,
        num_batches=2,
        batch_size=4,
        length=8,
        device=torch.device("cpu"),
        metrics=(GenerativeLLMMetricConfig(reference_model="toy-ref"),),
        sample_kwargs={"top_k": 8},
        metric_runner=runner,
    )

    assert model.training
    assert seen == {
        "metric_configs": (GenerativeLLMMetricConfig(reference_model="toy-ref"),),
        "num_pairs": 2,
    }
    assert results["generative_llm_metrics"]["centered_gm"]["mean"] == 1.0


def test_format_sample_eval_results_summarizes_default_metrics():
    line = format_sample_eval_results(
        {
            "generative_llm_metrics": {
                "centered_gm": {"mean": 1.0, "stderr": 0.1, "n": 2},
                "generative_ce_samples": {"mean": 2.0, "stderr": 0.2, "n": 2},
                "generative_ce_data": {"mean": 3.0, "stderr": 0.3, "n": 2},
            },
            "sample_entropy": {
                "samples": {"mean": 4.0, "stderr": 0.4, "n": 8},
                "data": {"mean": 5.0, "stderr": 0.5, "n": 8},
            },
        }
    )
    assert "centered_gm 1+/-0.1" in line
    assert "ce_samples 2+/-0.2" in line
    assert "ce_data 3+/-0.3" in line
    assert "tok_h_samples 4+/-0.4" in line
    assert "tok_h_data 5+/-0.5" in line


def test_format_sample_eval_results_prefixes_custom_metric_names():
    line = format_sample_eval_results(
        {
            "gpt2_small": {
                "centered_gm": {"mean": 1.0, "stderr": 0.1, "n": 2},
            },
            "entropy": {
                "samples": {"mean": 2.0, "stderr": 0.2, "n": 8},
            },
        }
    )
    assert "gpt2_small.centered_gm 1+/-0.1" in line
    assert "entropy.tok_h_samples 2+/-0.2" in line
