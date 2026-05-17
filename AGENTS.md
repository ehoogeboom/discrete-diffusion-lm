# Project conventions

## Docstrings

Default to one-line docstrings. Skip `Args:` / `Returns:` / `Raises:` blocks unless the signature is genuinely ambiguous, and don't restate the function name as a sentence. Document only the non-obvious why — math derivation, hidden invariant, surprising behavior, paper reference. Module docstrings: 1-3 lines max.

If removing a docstring (or sentence within one) wouldn't confuse a future reader, drop it.

## Architecture

The transformer backbone in `model.py` is shared by all methods. Method-specific behaviour (loss, sampling, attention mask, time conditioning, noise conditioning) lives under `methods/`. Use protocols for project-owned interfaces rather than subclassing. Framework-required subclasses such as `torch.nn.Module` are fine. When adding a new method:

1. Implement the `Method` protocol in `methods/base.py`.
2. Decide whether the backbone should be causal (`causal=True`) or bidirectional with time conditioning (`causal=False`, `time_cond=True`).
3. Pick or extend a vocab convention — the AR method uses GPT-2 BPE (50257 real tokens, vocab padded to 50304). Masked diffusion adds a `[MASK]` id at 50257.

D-MMD distillation does not fit the single-model `loss(model, batch)` shape; it lives in `distill.py` with its own loop and uses `methods/dmmd.py`'s `loss_gen` / `loss_aux` / `sample` directly.

## Errors

Do not use `try` / `except` or `try` / `finally` blocks in this repo. Let failures surface directly, or structure control flow explicitly before the failure point.

## Defensive Coding

Limit defensive coding. Prefer direct code with a small number of checks at real boundaries: config loading, user-facing entry points, external data, and shape assumptions that would otherwise fail unclearly. Do not add redundant guards, compatibility shims, broad fallbacks, or post-init validation for values already fixed by typed configs and local call sites.

## Configs

Repo-level training configs live in `config/*.py` and instantiate the frozen dataclass tree from `config.py` (`model`, `train.data`, `train.optim`, `train.validation`, `train.logging`, `train.logging.wandb`, `train.checkpoint`, `train.sample_eval`, `train.runtime`). Keep new run variants as code config files.
