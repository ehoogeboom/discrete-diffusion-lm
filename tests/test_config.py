from dataclasses import FrozenInstanceError

import pytest

from discrete_diffusion_lm.config import (
    GenerativeLLMMetricConfig,
    SampleEntropyMetricConfig,
    load_config,
)


def test_load_debug_config_from_config_folder():
    cfg = load_config("config/debug.py")
    assert cfg.method == "ar"
    assert cfg.model.vocab_size == 512
    assert cfg.model.block_size == 64
    assert cfg.train.data.dir == "none"
    assert cfg.train.runtime.device == "cpu"
    assert cfg.train.runtime.compile is False
    assert cfg.train.logging.wandb.enabled is False


def test_config_tree_is_frozen():
    cfg = load_config("config/debug.py")
    with pytest.raises(FrozenInstanceError):
        cfg.train.runtime.device = "cuda"
    assert cfg.train.runtime.device == "cpu"
    assert cfg.train.sample_eval.metrics == (
        GenerativeLLMMetricConfig(),
        SampleEntropyMetricConfig(),
    )


@pytest.mark.parametrize(
    "path",
    [
        "config/debug.py",
        "config/runpod_owt_small.py",
        "config/runpod_owt_small_masked.py",
    ],
)
def test_optimizer_defaults_are_consistent(path):
    optim = load_config(path).train.optim
    assert optim.weight_decay == pytest.approx(0.01)
    assert optim.beta1 == pytest.approx(0.9)
    assert optim.beta2 == pytest.approx(0.999)


@pytest.mark.parametrize("path", ["config/runpod_owt_small.py", "config/runpod_owt_small_masked.py"])
def test_production_configs_enable_wandb(path):
    assert load_config(path).train.logging.wandb.enabled is True


def test_non_python_config_path_raises():
    with pytest.raises(ValueError, match="must be Python modules"):
        load_config("config/debug")
