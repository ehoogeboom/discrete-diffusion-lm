"""Memmap shard loader. On-disk format: a flat uint16 array of token ids."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch


Split = Literal["train", "val"]


class MemmapDataset:
    def __init__(self, data_dir: str | Path, block_size: int):
        self.data_dir = Path(data_dir)
        self.block_size = block_size
        self._cache: dict[Split, np.memmap] = {}

    def _shard(self, split: Split) -> np.memmap:
        if split not in self._cache:
            # Re-open per worker to avoid leaking fds in DataLoader workers.
            self._cache[split] = np.memmap(
                self.data_dir / f"{split}.bin",
                dtype=np.uint16,
                mode="r",
            )
        return self._cache[split]

    def get_batch(
        self,
        split: Split,
        batch_size: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        data = self._shard(split)
        n = len(data) - self.block_size - 1
        ix = torch.randint(0, n, (batch_size,), generator=generator)
        # block_size + 1 so the AR method can split into (x, y).
        xs = np.stack(
            [data[i : i + self.block_size + 1].astype(np.int64) for i in ix.tolist()]
        )
        x = torch.from_numpy(xs)
        if device.type == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
        else:
            x = x.to(device)
        return x


class RandomTokenDataset:
    """Synthetic data for CPU/debug runs."""

    def __init__(self, vocab_size: int, block_size: int, seed: int = 0):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.gen = torch.Generator().manual_seed(seed)

    def get_batch(
        self,
        split: Split,
        batch_size: int,
        device: torch.device,
        **_,
    ) -> torch.Tensor:
        return torch.randint(
            0,
            self.vocab_size,
            (batch_size, self.block_size + 1),
            generator=self.gen,
            device="cpu",
        ).to(device)
