from discrete_diffusion_lm.config import (
    CheckpointConfig,
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    OptimConfig,
    RuntimeConfig,
    TrainConfig,
    ValidationConfig,
)


CONFIG = Config(
    method="md",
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
        checkpoint=CheckpointConfig(interval=10, out_dir="runs/debug-md"),
        runtime=RuntimeConfig(device="cpu", dtype="float32", compile=False),
    ),
)
