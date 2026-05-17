#!/usr/bin/env bash
set -euo pipefail

NAME="${RUNPOD_NAME:-ddlm-owt}"
GPU_ID="${RUNPOD_GPU_ID:-NVIDIA A100-SXM4-80GB}"
GPU_COUNT="${RUNPOD_GPU_COUNT:-1}"
TEMPLATE_ID="${RUNPOD_TEMPLATE_ID:-runpod-torch-v240}"
CONTAINER_DISK_GB="${RUNPOD_CONTAINER_DISK_GB:-80}"
VOLUME_GB="${RUNPOD_VOLUME_GB:-200}"
NETWORK_VOLUME_ID="${RUNPOD_NETWORK_VOLUME_ID:-}"
ENV_JSON='{"WANDB_API_KEY":"{{ RUNPOD_SECRET_wandb_api_key }}"}'

EXTRA=()
[[ -n "$NETWORK_VOLUME_ID" ]] && EXTRA+=(--network-volume-id "$NETWORK_VOLUME_ID")

runpodctl pod create \
  --name "$NAME" \
  --template-id "$TEMPLATE_ID" \
  --gpu-id "$GPU_ID" \
  --gpu-count "$GPU_COUNT" \
  --container-disk-in-gb "$CONTAINER_DISK_GB" \
  --volume-in-gb "$VOLUME_GB" \
  --ports "22/tcp" \
  --env "$ENV_JSON" \
  ${EXTRA[@]+"${EXTRA[@]}"} \
  --ssh
