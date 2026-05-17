"""CPU debug config for D-MMD distillation.

Expects a tiny masked teacher checkpoint at `runs/debug-md/ckpt_0000010.pt`.
Produce it first with `python -m discrete_diffusion_lm.train --config config/debug_masked.py`.
"""
from discrete_diffusion_lm.config import (
    CheckpointConfig,
    Config,
    DataConfig,
    DistillConfig,
    LoggingConfig,
    ModelConfig,
    OptimConfig,
    RuntimeConfig,
    TrainConfig,
    ValidationConfig,
)


CONFIG = Config(
    method="dmmd",
    model=ModelConfig(
        vocab_size=512,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_embd=64,
        dropout=0.0,
    ),
    train=TrainConfig(
        data=DataConfig(dir="none"),
        optim=OptimConfig(
            batch_size=4,
            grad_accum_steps=1,
            max_steps=20,
            lr=1e-3,
            warmup_steps=2,
        ),
        validation=ValidationConfig(interval=10, iters=4),
        logging=LoggingConfig(interval=1),
        checkpoint=CheckpointConfig(interval=10, out_dir="runs/debug-dmmd"),
        runtime=RuntimeConfig(device="cpu", dtype="float32", compile=False),
    ),
    distill=DistillConfig(
        teacher_ckpt="runs/debug-md/ckpt_0000010.pt",
        k=4,
        teacher_top_p=None,
    ),
)
