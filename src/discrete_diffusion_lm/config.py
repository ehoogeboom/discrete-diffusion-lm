"""Frozen config dataclass tree plus strict config loading."""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 50304  # GPT-2 BPE (50257) padded to a multiple of 64
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = False
    # Diffusion methods flip these on; AR leaves them at the defaults.
    causal: bool = True
    time_cond: bool = False
    # D-MMD (masked) injects per-sample Gaussian noise as a learned residual; see
    # Hoogeboom et al. 2026 §6.5 / Table 6 — essential for masked few-step quality.
    noise_cond: bool = False
    noise_dim: int = 128


@dataclass(frozen=True)
class DataConfig:
    dir: str = "data/owt"  # contains train.bin / val.bin, or "none" for random tokens


@dataclass(frozen=True)
class OptimConfig:
    batch_size: int = 64  # per-device microbatch
    grad_accum_steps: int = 8
    max_steps: int = 600_000
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 2_000
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    grad_clip: float = 1.0


@dataclass(frozen=True)
class ValidationConfig:
    interval: int = 1_000
    iters: int = 100


@dataclass(frozen=True)
class WandbConfig:
    enabled: bool = False
    project: str = "discrete-diffusion-lm"
    name: str | None = None
    mode: Literal["online", "offline", "disabled"] = "online"


@dataclass(frozen=True)
class LoggingConfig:
    interval: int = 10
    wandb: WandbConfig = field(default_factory=WandbConfig)


@dataclass(frozen=True)
class CheckpointConfig:
    interval: int = 5_000
    out_dir: str = "runs/owt-ar"
    keep: int = 10  # delete older `ckpt_*.pt` after each save, keeping the latest N


@dataclass(frozen=True)
class GenerativeLLMMetricConfig:
    reference_model: str = "gpt2-large"
    name: str = "generative_llm_metrics"


@dataclass(frozen=True)
class SampleEntropyMetricConfig:
    name: str = "sample_entropy"


SampleEvalMetricConfig = GenerativeLLMMetricConfig | SampleEntropyMetricConfig


def default_sample_eval_metrics() -> tuple[SampleEvalMetricConfig, ...]:
    return (GenerativeLLMMetricConfig(), SampleEntropyMetricConfig())


@dataclass(frozen=True)
class SampleEvalConfig:
    interval: int = 0
    iters: int = 4
    batch_size: int = 4
    metrics: tuple[SampleEvalMetricConfig, ...] = field(
        default_factory=default_sample_eval_metrics
    )
    temperature: float = 1.0
    top_k: int | None = 200
    top_p: float | None = None
    num_steps: int = 128

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", tuple(self.metrics))


@dataclass(frozen=True)
class RuntimeConfig:
    device: str = "cuda"
    dtype: Literal["float32", "bfloat16", "float16"] = "bfloat16"
    compile: bool = True
    seed: int = 0


@dataclass(frozen=True)
class TrainConfig:
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    sample_eval: SampleEvalConfig = field(default_factory=SampleEvalConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


@dataclass(frozen=True)
class DistillConfig:
    teacher_ckpt: str = ""           # path to a trained masked-diffusion checkpoint
    k: int = 16                      # number of student denoising steps at inference
    teacher_temperature: float = 1.0
    teacher_top_p: float | None = 0.85
    top_p_delta: float = 2.0         # masked-out-logit drop for top-p (§3.3, avoids gradient spikes)
    aux_uses_soft_target: bool = True  # §3.2: valid for masked diffusion
    aux_teacher_term: bool = True    # if False, aux fits only the student (vanilla MMD, no teacher regularization)
    aux_lr_scale: float = 1.0        # multiply optim.lr by this for the auxiliary
    t_eps: float = 1e-3
    # MMD requires β1=0 (Salimans 2024 §4); overrides pretraining default.
    beta1: float = 0.0
    beta2: float = 0.999


@dataclass(frozen=True)
class Config:
    method: Literal["ar", "md", "dmmd"] = "ar"
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    distill: DistillConfig | None = None


def _load_python_config(path: Path) -> Config:
    spec = importlib.util.spec_from_file_location(f"_ddlm_config_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"could not load Python config: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hasattr(module, "CONFIG"):
        cfg = module.CONFIG
    elif hasattr(module, "get_config"):
        cfg = module.get_config()
    else:
        raise ValueError(f"Python config {path} must define CONFIG or get_config()")
    if not isinstance(cfg, Config):
        raise TypeError(
            f"Python config {path} returned {type(cfg).__name__}, expected Config"
        )
    return cfg


def load_config(path: str | Path) -> Config:
    """Load a training config from a Python module that defines ``CONFIG``."""
    path = Path(path)
    if path.suffix != ".py":
        raise ValueError(f"config files must be Python modules, got {path}")
    return _load_python_config(path)
