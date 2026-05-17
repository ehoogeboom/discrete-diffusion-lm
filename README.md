# discrete-diffusion-lm

Unofficial, vibe-coded, third-party PyTorch reimplementation of **D-MMD**
(Hoogeboom et al., 2026, [arXiv:2603.20155](https://arxiv.org/abs/2603.20155))
— distilling masked discrete-diffusion language models into few-step students.

Includes the supporting from-scratch trainers needed to reproduce the paper's
setup end-to-end on OpenWebText:

| Method | What | From scratch | Distilled |
| --- | --- | --- | --- |
| `ar`   | Autoregressive next-token (GPT-style) | `train.py` | — |
| `md`   | Masked discrete diffusion (MD4) | `train.py` | — |
| `dmmd` | Masked D-MMD distillation; few-step student from an `md` teacher | — | `distill.py` |

All methods share the transformer backbone in `src/discrete_diffusion_lm/model.py`; only the loss, the attention mask, the time-conditioning path, and (for `dmmd`) a learned Gaussian-noise projection change.

## Results

> **Scale caveat.** The runs below use a **6L / 8H / 512-d** backbone
> (~30M non-embedding params), much smaller than the **GPT-2-small**-sized
> 12L / 12H / 768-d backbone used in the D-MMD and MD4 papers
> (~85M non-embedding params). Numbers are end-to-end pipeline-validation
> evidence, not paper-replication results. See [Scaling up](#scaling-up) for
> how to bump to the paper's scale.

Context 1024, GPT-2 BPE, OpenWebText. Sample-eval uses gpt2-large as the
reference via `gradient_moment.huggingface`. Each row: mean ± stderr from the
sample-eval metric.

### Teachers (trained from scratch, 99k steps)

| Teacher | sampler | top_p | centered_gm | ppl_samples | tok_h_samples |
|---|---|---:|---:|---:|---:|
| `md`  | 512-step masked diffusion | 1.00 | 1.35 | 207 | 5.69 |
| `md`  | 512-step masked diffusion | 0.95 | 1.15 | 117 | 5.54 |
| `md`  | 512-step masked diffusion | 0.90 | 0.99 | 73.3 | 5.38 |
| `md`  | 512-step masked diffusion | 0.85 | 0.93 | 50.3 | 5.23 |
| `md`  | 512-step masked diffusion | 0.80 | **0.88** | 35.7 | 5.06 |
| `ar`  | left-to-right             | 1.00 | 0.67 | 96.0 | 5.62 |
| `ar`  | left-to-right             | 0.95 | 0.44 | 40.3 | 5.30 |
| `ar`  | left-to-right             | 0.90 | **0.37** | 23.5 | 5.06 |
| `ar`  | left-to-right             | 0.85 | 0.38 | 14.9 | 4.81 |
| `ar`  | left-to-right             | 0.80 | 0.42 | 9.5 | 4.53 |

Two different shapes under top-p:
- The `md` teacher's `centered_gm` drops monotonically with tightening top_p
  over this range (1.35 → 0.88), tracking PPL.
- The `ar` teacher is U-shaped — dips around top_p=0.90 (0.37) and rebounds at
  0.80 (0.42) as mode-collapse kicks in, even though PPL keeps dropping.

### D-MMD students (distilled from the `md` teacher)

Same `md` teacher (top_p=1.0, 512 inference steps in the table above) → distilled
into a k-step student. Both runs: `aux_teacher_term=False` (vanilla MMD; critic
only fits the student, no teacher regularization), constant lr=2e-5, no decay,
sample-eval every 200 distill steps. Selected rows:

**k=32 student**:

| distill step | centered_gm | ppl_samples | tok_h_samples |
|---:|---:|---:|---:|
|    200 | 1.61 | 432 | 5.35 |
|   1000 | 1.52 | 43.5 | 4.76 |
|   1800 | 0.83 | 41.8 | 5.08 |
|   2600 | 0.88 | 55.9 | 5.27 |
|   3400 | 0.77 | 39.6 | 4.99 |
|   4200 | 0.82 | 52.1 | 5.16 |
|   4400 | 1.02 | 43.5 | 5.11 |

**k=16 student**:

| distill step | centered_gm | ppl_samples | tok_h_samples |
|---:|---:|---:|---:|
|    200 | 1.66 | 464 | 5.30 |
|   1000 | 1.19 | 40.7 | 4.74 |
|   1800 | 0.99 | 65.3 | 5.19 |
|   2600 | 0.79 | 45.1 | 5.00 |
|   3400 | 0.95 | 58.9 | 5.21 |
|   4200 | 0.61 | 30.6 | 4.44 |
|   4600 | 0.92 | 38.7 | 4.89 |

Reading:
- By ~step 2000 both students are at `centered_gm` ≈ 0.8–1.0, well below the
  512-step `md` teacher's 1.35.
- `ppl_samples` settles around 40–55 — far below the teacher's 207, because
  the student's sampler produces sharper sequences that look more typical
  under gpt2-large.
- The k=16 student tracks the k=32 student closely; halving sampling steps
  doesn't visibly hurt either metric at this scale.
- Runs were stopped at ~step 4400–4600 of a 20k schedule; the metrics are
  still moving and the comparison should be read as "early progress," not
  converged numbers. Raw per-step values for both runs are in
  `results/sample_evals_k{16,32}_no_teacher.csv` (gitignored).

## Install

```bash
pip install -e ".[dev]"
# Optional Gradient Moment sample-distribution eval against gpt2-large:
pip install -e ".[eval]"
```

The `eval` extra pulls [`gradient-moment`](https://github.com/ehoogeboom/gradient-moment)
directly from GitHub (requires PyTorch and CUDA at eval time).

## Prepare data

```bash
python scripts/prepare_owt.py --out data/owt
```

Downloads OpenWebText via `datasets`, tokenizes with the GPT-2 BPE (`tiktoken`), and writes `train.bin` / `val.bin` as `uint16` memmaps — same on-disk format as nanoGPT.

## Train

```bash
# CPU debug run on random tokens (no data prep needed)
python -m discrete_diffusion_lm.train --config config/debug.py

# Small AR teacher on OWT (6L/8H/512d, ~99k steps)
python -m discrete_diffusion_lm.train --config config/runpod_owt_small.py

# Small masked teacher on OWT (6L/8H/512d, ~99k steps; produces the `md` ckpt
# that the D-MMD distillation step expects)
python -m discrete_diffusion_lm.train --config config/runpod_owt_small_masked.py

# Multi-GPU (torchrun, single node)
torchrun --standalone --nproc_per_node=8 -m discrete_diffusion_lm.train \
    --config config/runpod_owt_small_masked.py
```

## Distill (D-MMD)

`distill.py` distills a trained masked-diffusion teacher into a few-step student.
Point `cfg.distill.teacher_ckpt` at an `md` checkpoint, then:

```bash
# Tiny CPU smoke (run config/debug_masked.py first to produce the teacher ckpt)
python -m discrete_diffusion_lm.distill --config config/dmmd_debug.py

# Full OWT, 16-step student
python -m discrete_diffusion_lm.distill --config config/dmmd_owt.py
```

Three networks are kept in memory: frozen teacher, trainable student (the few-step
generator), trainable auxiliary (tracks the student's induced distribution).
Outer-step parity alternates the generator and auxiliary updates per Algorithm 1.

Sample eval metrics are configured in code as frozen dataclasses. Add a metric by
adding another entry to `SampleEvalConfig(metrics=(...))`, for example:

```python
sample_eval=SampleEvalConfig(
    interval=5_000,
    metrics=(
        GenerativeLLMMetricConfig(reference_model="gpt2-large"),
        SampleEntropyMetricConfig(),
    ),
)
```

W&B is configured through `LoggingConfig`. Production configs enable it by
default and write `train/*`, `eval/*`, and `sample_eval/*` metrics from rank 0:

```python
logging=LoggingConfig(
    interval=10,
    wandb=WandbConfig(enabled=True, name="owt-ar"),
)
```

The RunPod create script injects `WANDB_API_KEY` from the RunPod secret named
`wandb_api_key`, so the key never needs to appear in shell history.

## RunPod

The repo includes a lightweight RunPod path for an official PyTorch template:

```bash
# Create a source bundle without local venv/data/runs caches
scripts/make_runpod_bundle.sh

# Create a 1x A100 80GB pod by default
scripts/runpod_create.sh
```

Upload + extract the bundle into `/workspace` (get host/port from `runpodctl ssh info <pod-id>`):

```bash
scp -i ~/.runpod/ssh/RunPod-Key-Go -P <port> \
  /tmp/discrete-diffusion-lm-runpod.tar.gz root@<host>:/workspace/bundle.tar.gz
ssh -i ~/.runpod/ssh/RunPod-Key-Go -p <port> root@<host> \
  'cd /workspace && tar --no-same-owner -xzf bundle.tar.gz && rm bundle.tar.gz'
```

`--no-same-owner` is required when extracting onto a network volume — RunPod's MooseFS root_squash blocks `tar`'s default chown.

Then on the pod:

```bash
cd /workspace/discrete-diffusion-lm
bash scripts/runpod_train.sh
```

Useful run options:

```bash
RUNPOD_GPU_ID="NVIDIA H100 80GB HBM3" scripts/runpod_create.sh
RUNPOD_GPU_COUNT=8 NPROC_PER_NODE=8 scripts/runpod_create.sh   # multi-GPU
TRAIN_CONFIG=config/debug.py PREPARE_DATA=0 RUN_TESTS=0 bash scripts/runpod_train.sh
```

### Scaling across GPUs (effective batch 512)

| Pod         | `batch_size` | `grad_accum_steps` | `RUNPOD_GPU_COUNT` | `NPROC_PER_NODE` |
| ----------- | -----------: | -----------------: | -----------------: | ---------------: |
| 1× 80GB     |          128 |                  4 |                  1 |                1 |
| 4× 80GB     |          128 |                  1 |                  4 |                1 |
| 8× 80GB     |           64 |                  1 |                  8 |                8 |

80 GB budget for GPT-2-small at seq 1024 (bf16 + flash + AdamW): 128 peaks ~34 GB (default), 256 fits but tight, 512 OOMs.

### Stop vs terminate

`pod stop` keeps `/workspace` and pauses GPU billing — use for same-pod iteration. `pod remove` wipes the pod volume but with the network volume above OWT bins survive, so the normal lifecycle is create → train → terminate.

### First-time setup: network volume + OWT prep

When a network volume is attached, RunPod mounts it at `/workspace` (replacing the pod volume). Our network volume is sized for the **bins only** (~17 GB), so during prep the HF datasets cache (peaks ~125 GB) must live on the container disk instead.

One-time, per account:

```bash
runpodctl nv create --name ddlm-data --data-center-id US-CA-2 --size 30
```

One-time, prep run on a **cheap pod** (tokenization is CPU-bound; the GPU sits at 0% for the entire ~50 min, so don't pay H100 prices for it). RTX 4000 Ada in US-CA-2 is ~$0.30/hr and fine:

```bash
RUNPOD_NAME=ddlm-prep \
RUNPOD_NETWORK_VOLUME_ID=<id> \
RUNPOD_CONTAINER_DISK_GB=200 \
RUNPOD_GPU_ID="NVIDIA RTX 4000 Ada Generation" \
scripts/runpod_create.sh
# Upload + extract bundle into /workspace, then on the pod:
cd /workspace/discrete-diffusion-lm
python3 -m pip install -e ".[data]"
HF_HOME=/root/hf_cache python3 scripts/prepare_owt.py --out data/owt
```

Why `HF_HOME=/root/hf_cache`: keeps the ~125 GB HF cache on the container disk (200 GB) instead of the 30 GB network volume. The bins (`train.bin` / `val.bin`) still land on `/workspace` (i.e. the network volume) via `--out data/owt`. Terminate the prep pod once the bins are written.

Steady state (every subsequent pod):

```bash
RUNPOD_NETWORK_VOLUME_ID=<id> scripts/runpod_create.sh
# On the pod: prep is skipped automatically (bins already on the network volume).
bash scripts/runpod_train.sh
```

Default `RUNPOD_CONTAINER_DISK_GB=80` is fine for steady-state — no HF cache needed.

Notes on the OWT prep step (`scripts/prepare_owt.py`):

- Raw OWT decoded to arrow (~38 GB) + parallel tokenization tmp shards (~60 GB) + intermediate files together peak around ~125 GB of HF cache.
- The final bin-write phase (`writing train.bin: ...`) is single-threaded Python and takes ~30 min on top of tokenization. The GPU sits idle during this — not a hang.

## Layout

```
config/
    debug.py                    CPU smoke (AR)
    debug_masked.py             CPU smoke (masked diffusion)
    dmmd_debug.py               CPU smoke (D-MMD distillation)
    runpod_owt_small.py         6L/8H/512d AR teacher (99k steps)
    runpod_owt_small_masked.py  6L/8H/512d masked teacher (99k steps)
    dmmd_owt.py                 D-MMD student distilled from runpod_owt_small_masked
src/discrete_diffusion_lm/
    model.py            shared transformer backbone (causal + optional time-cond)
    config.py           frozen config dataclass tree
    data.py             memmap shard loader
    tokenizer.py        tiktoken GPT-2 wrapper
    train.py            single-/multi-GPU AdamW training loop
    sample.py           sampling entry point (dispatches on method)
    sample_eval.py      optional gradient_moment eval over generated samples
    methods/
        base.py         Method interface
        ar.py           autoregressive
        masked.py       MD4-style masked diffusion
scripts/
    prepare_owt.py      download + tokenize OWT to memmap
tests/
```

## Scaling up

The provided `runpod_owt_small*` configs use a 6L/8H/512d backbone (a fraction
of the GPT-2-small scale used in MD4 / D-MMD). To replicate the paper's setup,
fork `runpod_owt_small_masked.py` and bump `ModelConfig` to
`n_layer=12, n_head=12, n_embd=768` with `batch_size`/`grad_accum_steps` chosen
from the table above.
