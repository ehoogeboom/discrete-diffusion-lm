"""D-MMD distillation loop.

Three models: a frozen masked-diffusion teacher loaded from `cfg.distill.teacher_ckpt`,
a trainable student (the few-step generator), and a trainable auxiliary that tracks
the student's induced distribution. Outer-step parity alternates `loss_gen` / `loss_aux`
per Algorithm 1 in Hoogeboom et al. 2026.
"""
from __future__ import annotations

import argparse
import math
import os
import time
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict, replace
from numbers import Number
from pathlib import Path
from typing import Any

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from discrete_diffusion_lm.config import Config, ModelConfig, load_config
from discrete_diffusion_lm.data import MemmapDataset, RandomTokenDataset
from discrete_diffusion_lm.methods.dmmd import DMMD
from discrete_diffusion_lm.model import TransformerLM
from discrete_diffusion_lm.sample_eval import (
    check_sample_eval_available,
    format_sample_eval_results,
    run_sample_eval,
)


def _lr(step: int, optim) -> float:
    if step < optim.warmup_steps:
        return optim.lr * (step + 1) / optim.warmup_steps
    if step >= optim.max_steps:
        return optim.min_lr
    progress = (step - optim.warmup_steps) / max(1, optim.max_steps - optim.warmup_steps)
    return optim.min_lr + 0.5 * (optim.lr - optim.min_lr) * (
        1.0 + math.cos(math.pi * progress)
    )


def _build_optimizer(model: torch.nn.Module, optim, runtime, lr_scale: float = 1.0):
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": optim.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    use_fused = (runtime.device == "cuda")
    return torch.optim.AdamW(
        groups,
        lr=optim.lr * lr_scale,
        betas=(optim.beta1, optim.beta2),
        fused=use_fused,
    )


def _autocast_ctx(device_type: str, dtype: str):
    if device_type != "cuda" or dtype == "float32":
        return nullcontext()
    return torch.amp.autocast(device_type=device_type, dtype=getattr(torch, dtype))


def _maybe_init_ddp() -> tuple[bool, int, int, int]:
    if "RANK" not in os.environ:
        return False, 0, 0, 1
    torch.distributed.init_process_group(backend="nccl")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    return True, rank, local_rank, world


def _init_wandb(cfg, out_dir: Path):
    wandb_cfg = cfg.train.logging.wandb
    if not wandb_cfg.enabled:
        return None
    import wandb

    return wandb.init(
        project=wandb_cfg.project,
        name=wandb_cfg.name,
        mode=wandb_cfg.mode,
        dir=str(out_dir),
        config=asdict(cfg),
    )


def _log_wandb(run, metrics: Mapping[str, float], step: int) -> None:
    if run is not None:
        run.log(dict(metrics), step=step)


def _flatten_numeric(prefix: str, values: Mapping[str, Any]) -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in values.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flat.update(_flatten_numeric(name, value))
        elif isinstance(value, Number) and not isinstance(value, bool):
            flat[name] = float(value)
    return flat


def _load_teacher(ckpt_path: Path, device: torch.device) -> tuple[TransformerLM, ModelConfig]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("method") not in {"md", "masked"}:
        raise ValueError(
            f"teacher checkpoint at {ckpt_path} has method={ckpt.get('method')!r}; "
            "expected a masked-diffusion ('md') checkpoint."
        )
    teacher_cfg = ModelConfig(**ckpt["config"]["model"])
    teacher = TransformerLM(teacher_cfg)
    teacher.load_state_dict(ckpt["model"], strict=True)
    teacher.to(device).eval().requires_grad_(False)
    return teacher, teacher_cfg


def _init_from_teacher(model: TransformerLM, teacher_state: Mapping[str, torch.Tensor]) -> None:
    """Load teacher weights into student/aux; noise_proj keeps its fresh init (strict=False)."""
    missing, unexpected = model.load_state_dict(teacher_state, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected teacher keys when initializing student/aux: {unexpected}")
    # `missing` should only contain noise_proj.* — anything else means a real shape mismatch.
    allowed_prefix = ("noise_proj.",)
    bad = [k for k in missing if not k.startswith(allowed_prefix)]
    if bad:
        raise RuntimeError(f"missing teacher keys: {bad}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/dmmd_owt.py", help="Python config file")
    args = p.parse_args()

    cfg: Config = load_config(args.config)
    if cfg.method != "dmmd":
        raise ValueError(f"distill.py requires cfg.method='dmmd', got {cfg.method!r}")
    if cfg.distill is None:
        raise ValueError("distill.py requires cfg.distill to be set")
    dcfg = cfg.distill

    method = DMMD(
        teacher_temperature=dcfg.teacher_temperature,
        teacher_top_p=dcfg.teacher_top_p,
        top_p_delta=dcfg.top_p_delta,
        aux_uses_soft_target=dcfg.aux_uses_soft_target,
        aux_teacher_term=dcfg.aux_teacher_term,
        t_eps=dcfg.t_eps,
        k=dcfg.k,
    )
    cfg = replace(cfg, model=method.adjust_model_config(cfg.model))
    if cfg.train.sample_eval.interval > 0:
        check_sample_eval_available(cfg.train.sample_eval.metrics)

    is_ddp, rank, local_rank, world = _maybe_init_ddp()
    master = (rank == 0)

    if cfg.train.runtime.device == "cuda" and not torch.cuda.is_available():
        print("[warn] cuda requested but unavailable, falling back to cpu")
        cfg = replace(
            cfg,
            train=replace(
                cfg.train,
                runtime=replace(
                    cfg.train.runtime,
                    device="cpu",
                    dtype="float32",
                    compile=False,
                ),
            ),
        )
    device = torch.device(f"cuda:{local_rank}" if is_ddp else cfg.train.runtime.device)
    torch.manual_seed(cfg.train.runtime.seed + rank)

    out_dir = Path(cfg.train.checkpoint.out_dir)
    if master:
        out_dir.mkdir(parents=True, exist_ok=True)
    wandb_run = _init_wandb(cfg, out_dir) if master else None

    teacher, teacher_cfg = _load_teacher(Path(dcfg.teacher_ckpt), device)
    if teacher_cfg.vocab_size != cfg.model.vocab_size or teacher_cfg.block_size != cfg.model.block_size:
        raise ValueError(
            "teacher and student must share vocab_size and block_size; "
            f"teacher={teacher_cfg.vocab_size}/{teacher_cfg.block_size} "
            f"student={cfg.model.vocab_size}/{cfg.model.block_size}"
        )
    teacher_state = {k: v.clone() for k, v in teacher.state_dict().items()}

    student = TransformerLM(cfg.model).to(device)
    aux = TransformerLM(cfg.model).to(device)
    _init_from_teacher(student, teacher_state)
    _init_from_teacher(aux, teacher_state)
    raw_student, raw_aux = student, aux

    use_synthetic = cfg.train.data.dir in (None, "none")
    if use_synthetic:
        dataset = RandomTokenDataset(
            cfg.model.vocab_size,
            cfg.model.block_size,
            seed=cfg.train.runtime.seed + rank,
        )
    else:
        dataset = MemmapDataset(cfg.train.data.dir, block_size=cfg.model.block_size)

    if master:
        n_params = raw_student.num_params(non_embedding=True)
        print(
            f"distill: student={n_params / 1e6:.2f}M non-embedding params; "
            f"method=dmmd k={dcfg.k} teacher={dcfg.teacher_ckpt}"
        )

    if cfg.train.runtime.compile:
        student = torch.compile(student)
        aux = torch.compile(aux)
        teacher = torch.compile(teacher)
    if is_ddp:
        student = DDP(student, device_ids=[local_rank])
        aux = DDP(aux, device_ids=[local_rank])

    distill_optim = replace(cfg.train.optim, beta1=dcfg.beta1, beta2=dcfg.beta2)
    gen_opt = _build_optimizer(raw_student, distill_optim, cfg.train.runtime)
    aux_opt = _build_optimizer(raw_aux, distill_optim, cfg.train.runtime, lr_scale=dcfg.aux_lr_scale)
    autocast = lambda: _autocast_ctx(device.type, cfg.train.runtime.dtype)
    scaler = torch.amp.GradScaler(
        enabled=(device.type == "cuda" and cfg.train.runtime.dtype == "float16")
    )

    step = 0
    t_last = time.time()
    last_metrics: dict[str, float] = {}  # keeps most-recent per-phase scalars across the gen/aux alternation
    while step < cfg.train.optim.max_steps:
        lr = _lr(step, cfg.train.optim)
        for g in gen_opt.param_groups:
            g["lr"] = lr
        for g in aux_opt.param_groups:
            g["lr"] = lr * dcfg.aux_lr_scale

        is_gen = (step % 2 == 0)
        active_model = student if is_gen else aux
        active_opt = gen_opt if is_gen else aux_opt
        loss_fn = method.loss_gen if is_gen else method.loss_aux

        active_opt.zero_grad(set_to_none=True)
        loss_accum = 0.0
        log_sums: dict[str, float] = {}
        for micro in range(cfg.train.optim.grad_accum_steps):
            if is_ddp:
                active_model.require_backward_grad_sync = (
                    micro == cfg.train.optim.grad_accum_steps - 1
                )
            batch = dataset.get_batch("train", cfg.train.optim.batch_size, device)
            with autocast():
                out = loss_fn(student, teacher, aux, batch)
            loss = out.loss / cfg.train.optim.grad_accum_steps
            scaler.scale(loss).backward()
            loss_accum += loss.item()
            for key, value in out.log.items():
                if isinstance(value, Number) and not isinstance(value, bool):
                    log_sums[key] = log_sums.get(key, 0.0) + float(value)

        if cfg.train.optim.grad_clip > 0:
            scaler.unscale_(active_opt)
            torch.nn.utils.clip_grad_norm_(
                (raw_student if is_gen else raw_aux).parameters(),
                cfg.train.optim.grad_clip,
            )
        scaler.step(active_opt)
        scaler.update()

        if master:
            for key, value in log_sums.items():
                last_metrics[key] = value / cfg.train.optim.grad_accum_steps

        if master and step % cfg.train.logging.interval == 0:
            dt = time.time() - t_last
            t_last = time.time()
            ms_per_step = dt * 1000 / max(1, cfg.train.logging.interval)
            metrics = {f"train/{key}": value for key, value in last_metrics.items()}
            metrics["train/lr"] = lr
            metrics["train/ms_per_step"] = ms_per_step
            metrics["train/phase"] = 0.0 if is_gen else 1.0
            tag = "GEN" if is_gen else "AUX"
            gen_l = last_metrics.get("gen_loss", float("nan"))
            aux_l = last_metrics.get("aux_loss", float("nan"))
            print(
                f"step {step:>7d} [{tag}] | gen {gen_l:.4f} | aux {aux_l:.4f} | "
                f"lr {lr:.2e} | {ms_per_step:.1f} ms/step"
            )
            _log_wandb(wandb_run, metrics, step)

        if (
            step > 0
            and cfg.train.sample_eval.interval > 0
            and step % cfg.train.sample_eval.interval == 0
        ):
            if master:
                results = run_sample_eval(
                    raw_student,
                    method,
                    dataset,
                    num_batches=cfg.train.sample_eval.iters,
                    batch_size=cfg.train.sample_eval.batch_size,
                    length=cfg.model.block_size,
                    device=device,
                    metrics=cfg.train.sample_eval.metrics,
                    sample_kwargs={
                        "temperature": cfg.train.sample_eval.temperature,
                        "top_k": cfg.train.sample_eval.top_k,
                        "top_p": cfg.train.sample_eval.top_p,
                        "num_steps": cfg.train.sample_eval.num_steps,
                    },
                )
                print(f"  {format_sample_eval_results(results)}")
                _log_wandb(wandb_run, _flatten_numeric("sample_eval", results), step)
            if is_ddp:
                torch.distributed.barrier()

        if master and step > 0 and step % cfg.train.checkpoint.interval == 0:
            ckpt = {
                "student": raw_student.state_dict(),
                "aux": raw_aux.state_dict(),
                "gen_opt": gen_opt.state_dict(),
                "aux_opt": aux_opt.state_dict(),
                "step": step,
                "config": asdict(cfg),
                "method": "dmmd",
            }
            torch.save(ckpt, out_dir / f"ckpt_{step:07d}.pt")
            for old in sorted(out_dir.glob("ckpt_*.pt"))[: -cfg.train.checkpoint.keep]:
                old.unlink()

        step += 1

    if wandb_run is not None:
        wandb_run.finish()
    if is_ddp:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
