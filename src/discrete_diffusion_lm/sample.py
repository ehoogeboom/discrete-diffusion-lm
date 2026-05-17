"""Sampling entry point. Dispatches on the method stored in the checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from discrete_diffusion_lm import methods
from discrete_diffusion_lm.config import ModelConfig
from discrete_diffusion_lm.model import TransformerLM
from discrete_diffusion_lm.tokenizer import decode, encode


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--prompt", default="")
    p.add_argument("--num-samples", type=int, default=4)
    p.add_argument("--length", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=200)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"]["model"])
    method = methods.build(ckpt["method"])

    model = TransformerLM(cfg).to(args.device)
    # D-MMD checkpoints store the student under "student"; other methods use "model".
    state_key = "student" if ckpt["method"] == "dmmd" else "model"
    model.load_state_dict(ckpt[state_key])
    model.eval()

    prompt_ids = encode(args.prompt) if args.prompt else None
    prompt = (
        torch.tensor(prompt_ids, dtype=torch.long, device=args.device)
        .unsqueeze(0)
        .repeat(args.num_samples, 1)
        if prompt_ids
        else None
    )
    samples = method.sample(
        model,
        args.num_samples,
        args.length,
        torch.device(args.device),
        prompt=prompt,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    for i, s in enumerate(samples.tolist()):
        print(f"--- sample {i} ---")
        print(decode(s))


if __name__ == "__main__":
    main()
