"""Run sample_eval on a saved checkpoint, sweeping over top_p values.

Loads the reference (gpt2-large) once and reuses it for every top_p, so the
expensive HF download + GPU upload happens a single time.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from discrete_diffusion_lm.config import (
    GenerativeLLMMetricConfig,
    SampleEntropyMetricConfig,
    load_config,
)
from discrete_diffusion_lm.data import MemmapDataset
from discrete_diffusion_lm.methods import build
from discrete_diffusion_lm.model import TransformerLM
from discrete_diffusion_lm.sample_eval import (
    format_sample_eval_results,
    run_sample_eval,
)


def _flatten(prefix: str, mapping):
    flat = {}
    for k, v in mapping.items():
        path = f"{prefix}/{k}"
        if isinstance(v, dict):
            flat.update(_flatten(path, v))
        elif isinstance(v, (int, float)):
            flat[path] = float(v)
    return flat


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--config", required=True, type=Path, help="Training config that produced this checkpoint")
    p.add_argument("--top-p", type=float, nargs="+", default=[1.0, 0.95, 0.9, 0.85, 0.8])
    p.add_argument("--samples", type=int, default=2048, help="Total samples per top_p")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--num-steps", type=int, default=512, help="Diffusion sampling steps (ignored for AR)")
    p.add_argument("--output", type=Path, default=Path("sample_eval_results.json"))
    args = p.parse_args()

    cfg = load_config(args.config)
    method = build(cfg.method)
    model_cfg = method.adjust_model_config(cfg.model)

    device = torch.device("cuda")
    model = TransformerLM(model_cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt["model"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    print(f"loaded {args.checkpoint} (step {ckpt.get('step', '?')})")

    dataset = MemmapDataset(cfg.train.data.dir, block_size=cfg.model.block_size)

    metric_configs = cfg.train.sample_eval.metrics

    # Load reference (gpt2-large) once; share across all top_p values.
    from gradient_moment import (
        evaluate,
        make_generative_llm_metrics,
        make_sample_entropy_metric,
    )
    from discrete_diffusion_lm.sample_eval import _load_gradient_moment_tools

    _, load_reference, causal_lm_forward, _, _ = _load_gradient_moment_tools()

    preloaded_refs: dict[str, torch.nn.Module] = {}
    for mc in metric_configs:
        if isinstance(mc, GenerativeLLMMetricConfig) and mc.reference_model not in preloaded_refs:
            print(f"loading reference {mc.reference_model}...")
            preloaded_refs[mc.reference_model] = load_reference(mc.reference_model, device)

    def make_runner():
        def runner(batches, _configs):
            metrics = []
            for mc in metric_configs:
                if isinstance(mc, GenerativeLLMMetricConfig):
                    metrics.append(
                        make_generative_llm_metrics(
                            causal_lm_forward,
                            preloaded_refs[mc.reference_model],
                            name=mc.name,
                        )
                    )
                elif isinstance(mc, SampleEntropyMetricConfig):
                    metrics.append(make_sample_entropy_metric(name=mc.name))
            torch_batches = (
                (
                    torch.from_numpy(s).long().to(device),
                    torch.from_numpy(d).long().to(device),
                )
                for s, d in batches
            )
            return evaluate(metrics, torch_batches)
        return runner

    num_batches = args.samples // args.batch_size
    print(f"sweep: {len(args.top_p)} top_p values, {num_batches} batches of {args.batch_size} each")

    all_results: dict[str, dict] = {}
    for top_p in args.top_p:
        sample_kwargs = {
            "temperature": args.temperature,
            "top_p": top_p if top_p < 1.0 else None,
            "top_k": None,
        }
        if method.name != "ar":
            sample_kwargs["num_steps"] = args.num_steps

        print(f"=== top_p={top_p} ===")
        results = run_sample_eval(
            model,
            method,
            dataset,
            num_batches=num_batches,
            batch_size=args.batch_size,
            length=cfg.model.block_size,
            device=device,
            metrics=metric_configs,
            sample_kwargs=sample_kwargs,
            metric_runner=make_runner(),
        )
        print(format_sample_eval_results(results))
        flat = {}
        for name, result in results.items():
            if isinstance(result, dict):
                flat.update(_flatten(name, result))
        all_results[f"top_p_{top_p:.2f}"] = flat

        args.output.write_text(json.dumps(all_results, indent=2))
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
