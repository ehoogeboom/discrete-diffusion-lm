#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-/tmp/discrete-diffusion-lm-runpod.tar.gz}"

COPYFILE_DISABLE=1 tar --no-xattrs -czf "$OUT" \
  --exclude ".DS_Store" \
  --exclude "._*" \
  --exclude ".venv" \
  --exclude ".pytest_cache" \
  --exclude "__pycache__" \
  --exclude "*.pyc" \
  --exclude "data" \
  --exclude "runs" \
  -C "$ROOT/.." \
  discrete-diffusion-lm \
  gradient_moment

echo "$OUT"
