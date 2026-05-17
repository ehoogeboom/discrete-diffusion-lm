"""Training loop. Single-GPU by default; torchrun-friendly for multi-GPU DDP."""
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

from discrete_diffusion_lm import methods
from discrete_diffusion_lm.config import load_config
from discrete_diffusion_lm.data import MemmapDataset, RandomTokenDataset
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


def _build_optimizer(model: torch.nn.Module, optim, runtime) -> torch.optim.Optimizer:
    # Apply weight decay only to 2-D params (matmul / embedding weights).
    decay, no_decay = [], []
    for n, p in model.named_parameters():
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
        lr=optim.lr,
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


def _sample_kwargs(method, cfg) -> dict:
    kwargs = {"temperature": cfg.temperature, "top_k": cfg.top_k, "top_p": cfg.top_p}
    if method.name != "ar":
        kwargs["num_steps"] = cfg.num_steps
    return kwargs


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


@torch.no_grad()
def _evaluate(model, method, dataset, splits, batch_size, iters, device):
    model.eval()
    out = {}
    for split in splits:
        losses = torch.zeros(iters)
        for k in range(iters):
            batch = dataset.get_batch(split, batch_size, device)
            losses[k] = method.loss(model, batch).loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/owt.py", help="Python config file")
    args = p.parse_args()

    cfg = load_config(args.config)

    method = methods.build(cfg.method)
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

    use_synthetic = cfg.train.data.dir in (None, "none")
    if use_synthetic:
        dataset = RandomTokenDataset(
            cfg.model.vocab_size,
            cfg.model.block_size,
            seed=cfg.train.runtime.seed + rank,
        )
    else:
        dataset = MemmapDataset(cfg.train.data.dir, block_size=cfg.model.block_size)

    model = TransformerLM(cfg.model).to(device)
    raw_model = model
    if master:
        n_params = model.num_params(non_embedding=True)
        print(
            f"model: {n_params / 1e6:.2f}M non-embedding params; "
            f"method={method.name}"
        )

    if cfg.train.runtime.compile:
        model = torch.compile(model)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank])

    optimizer = _build_optimizer(raw_model, cfg.train.optim, cfg.train.runtime)
    autocast = lambda: _autocast_ctx(device.type, cfg.train.runtime.dtype)
    scaler = torch.amp.GradScaler(
        enabled=(device.type == "cuda" and cfg.train.runtime.dtype == "float16")
    )

    step = 1
    t_last = time.time()
    while step <= cfg.train.optim.max_steps:
        lr = _lr(step - 1, cfg.train.optim)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        log_sums: dict[str, float] = {}
        for micro in range(cfg.train.optim.grad_accum_steps):
            if is_ddp:
                model.require_backward_grad_sync = (
                    micro == cfg.train.optim.grad_accum_steps - 1
                )
            batch = dataset.get_batch("train", cfg.train.optim.batch_size, device)
            with autocast():
                out = method.loss(model, batch)
            loss = out.loss / cfg.train.optim.grad_accum_steps
            scaler.scale(loss).backward()
            loss_accum += loss.item()
            for key, value in out.log.items():
                if isinstance(value, Number) and not isinstance(value, bool):
                    log_sums[key] = log_sums.get(key, 0.0) + float(value)
        if cfg.train.optim.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                raw_model.parameters(),
                cfg.train.optim.grad_clip,
            )
        scaler.step(optimizer)
        scaler.update()

        if master and step % cfg.train.logging.interval == 0:
            dt = time.time() - t_last
            t_last = time.time()
            ms_per_step = dt * 1000 / max(1, cfg.train.logging.interval)
            train_metrics = {
                f"train/{key}": value / cfg.train.optim.grad_accum_steps
                for key, value in log_sums.items()
            }
            train_metrics["train/loss"] = loss_accum
            train_metrics["train/lr"] = lr
            train_metrics["train/ms_per_step"] = ms_per_step
            print(
                f"step {step:>7d} | loss {loss_accum:.4f} | "
                f"lr {lr:.2e} | {ms_per_step:.1f} ms/step"
            )
            _log_wandb(wandb_run, train_metrics, step)

        if (
            master
            and step % cfg.train.validation.interval == 0
            and not use_synthetic
        ):
            losses = _evaluate(
                raw_model,
                method,
                dataset,
                ("train", "val"),
                cfg.train.optim.batch_size,
                cfg.train.validation.iters,
                device,
            )
            print(f"  eval: train {losses['train']:.4f}  val {losses['val']:.4f}")
            _log_wandb(
                wandb_run,
                {f"eval/{split}/loss": loss for split, loss in losses.items()},
                step,
            )
        if (
            is_ddp
            and step % cfg.train.validation.interval == 0
            and not use_synthetic
        ):
            torch.distributed.barrier()

        if (
            cfg.train.sample_eval.interval > 0
            and step % cfg.train.sample_eval.interval == 0
        ):
            if master:
                results = run_sample_eval(
                    raw_model,
                    method,
                    dataset,
                    num_batches=cfg.train.sample_eval.iters,
                    batch_size=cfg.train.sample_eval.batch_size,
                    length=cfg.model.block_size,
                    device=device,
                    metrics=cfg.train.sample_eval.metrics,
                    sample_kwargs=_sample_kwargs(method, cfg.train.sample_eval),
                )
                print(f"  {format_sample_eval_results(results)}")
                _log_wandb(wandb_run, _flatten_numeric("sample_eval", results), step)
            if is_ddp:
                torch.distributed.barrier()

        if master and step % cfg.train.checkpoint.interval == 0:
            ckpt = {
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "config": asdict(cfg),
                "method": method.name,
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
