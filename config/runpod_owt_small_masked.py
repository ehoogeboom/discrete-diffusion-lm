from discrete_diffusion_lm.config import (
    CheckpointConfig,
    Config,
    DataConfig,
    GenerativeLLMMetricConfig,
    LoggingConfig,
    ModelConfig,
    OptimConfig,
    RuntimeConfig,
    SampleEvalConfig,
    SampleEntropyMetricConfig,
    TrainConfig,
    ValidationConfig,
    WandbConfig,
)


CONFIG = Config(
    method="md",
    model=ModelConfig(
        vocab_size=50304,
        block_size=1024,
        n_layer=6,
        n_head=8,
        n_embd=512,
        dropout=0.0,
    ),
    train=TrainConfig(
        data=DataConfig(dir="data/owt"),
        optim=OptimConfig(
            batch_size=64,
            grad_accum_steps=8,
            max_steps=100_000,
            lr=6e-4,
            min_lr=6e-5,
            warmup_steps=2_000,
            grad_clip=1.0,
        ),
        validation=ValidationConfig(interval=1_000, iters=100),
        logging=LoggingConfig(
            interval=10,
            wandb=WandbConfig(enabled=True, name="runpod-md-small"),
        ),
        checkpoint=CheckpointConfig(interval=1_000, out_dir="runs/runpod-md-small"),
        sample_eval=SampleEvalConfig(
            interval=0,
            iters=128,
            batch_size=4,
            metrics=(
                GenerativeLLMMetricConfig(reference_model="gpt2-large"),
                SampleEntropyMetricConfig(),
            ),
            temperature=1.0,
            top_k=200,
        ),
        runtime=RuntimeConfig(device="cuda", dtype="bfloat16", compile=True, seed=0),
    ),
)
