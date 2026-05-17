"""OWT D-MMD distillation: 16-step masked student from a trained MD4 teacher.

Sized to the `runpod_owt_small_masked` teacher (6L/8H/512d).
"""
from discrete_diffusion_lm.config import (
    CheckpointConfig,
    Config,
    DataConfig,
    DistillConfig,
    GenerativeLLMMetricConfig,
    LoggingConfig,
    ModelConfig,
    OptimConfig,
    RuntimeConfig,
    SampleEntropyMetricConfig,
    SampleEvalConfig,
    TrainConfig,
    ValidationConfig,
    WandbConfig,
)


CONFIG = Config(
    method="dmmd",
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
            batch_size=32,        # 3 models in memory; halve student batch from the md run
            grad_accum_steps=16,
            max_steps=20_000,
            lr=2e-5,
            min_lr=2e-5,          # constant LR after warmup (no decay)
            warmup_steps=1_000,
            grad_clip=1.0,
        ),
        validation=ValidationConfig(interval=1_000, iters=0),  # no val loss for D-MMD
        logging=LoggingConfig(
            interval=10,
            wandb=WandbConfig(enabled=True, name="owt-mmd-k16-no-teacher"),
        ),
        checkpoint=CheckpointConfig(interval=1_000, out_dir="runs/owt-mmd-k16"),
        sample_eval=SampleEvalConfig(
            interval=200,
            iters=128,
            batch_size=4,
            metrics=(
                GenerativeLLMMetricConfig(reference_model="gpt2-large"),
                SampleEntropyMetricConfig(),
            ),
            temperature=1.0,
            top_k=None,
            top_p=1.0,
            num_steps=16,
        ),
        runtime=RuntimeConfig(device="cuda", dtype="bfloat16", compile=True, seed=0),
    ),
    distill=DistillConfig(
        teacher_ckpt="runs/runpod-md-small/ckpt_0099000.pt",
        k=16,
        teacher_temperature=1.0,
        teacher_top_p=0.85,        # Table 5 default for the masked teacher
        aux_uses_soft_target=True,
        aux_teacher_term=False,    # vanilla MMD: critic fits only the student, no teacher regularization
        aux_lr_scale=1.0,
    ),
)
