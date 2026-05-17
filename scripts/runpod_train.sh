#!/usr/bin/env bash
set -euo pipefail

WORKDIR="${WORKDIR:-/workspace/discrete-diffusion-lm}"
GRADIENT_MOMENT_DIR="${GRADIENT_MOMENT_DIR:-/workspace/gradient_moment}"
OWT_PATH="data/owt"

# Keep HuggingFace caches on the persistent volume; the container disk is
# typically ~80G and overflows during OpenWebText prep.
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"

# If a RunPod network volume is mounted, store OWT bins there so they persist
# across pod recreations. Falls back to the pod volume otherwise.
if [[ -d /runpod-volume ]]; then
  DATA_DIR="${DATA_DIR:-/runpod-volume/owt}"
  mkdir -p "$DATA_DIR" "$WORKDIR/data"
  rm -rf "$WORKDIR/$OWT_PATH"
  ln -s "$DATA_DIR" "$WORKDIR/$OWT_PATH"
fi

cd "$WORKDIR"

TRAIN_CONFIG="${TRAIN_CONFIG:-config/runpod_owt.py}"

if [[ -z "${WANDB_API_KEY:-}" && -r /proc/1/environ ]]; then
  WANDB_API_KEY="$(
    tr '\000' '\n' < /proc/1/environ | sed -n 's/^WANDB_API_KEY=//p' | head -n 1
  )"
  export WANDB_API_KEY
fi

python3 -m pip install --upgrade pip
python3 -m pip install -e ".[dev,data,wandb]"
if [[ -d "$GRADIENT_MOMENT_DIR" ]]; then
  python3 -m pip install -e "$GRADIENT_MOMENT_DIR[huggingface]"
else
  python3 -m pip install "gradient-moment[huggingface]"
fi
if [[ "${INSTALL_JAX_CUDA:-0}" == "1" ]]; then
  python3 -m pip install -U "jax[cuda12]"
fi

if [[ "${RUN_TESTS:-1}" == "1" ]]; then
  python3 -m pytest -q
fi

if [[ "${PREPARE_DATA:-1}" == "1" && ! -f "$OWT_PATH/train.bin" ]]; then
  python3 scripts/prepare_owt.py --out "$OWT_PATH"
fi

if [[ "${NPROC_PER_NODE:-1}" -gt 1 ]]; then
  exec torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-1}" \
    -m discrete_diffusion_lm.train --config "$TRAIN_CONFIG"
fi

exec python3 -m discrete_diffusion_lm.train --config "$TRAIN_CONFIG"
