"""Download OpenWebText and tokenize to a uint16 memmap (nanoGPT-format)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from discrete_diffusion_lm.tokenizer import EOT_ID, gpt2_encoder
from datasets import load_dataset  # type: ignore


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/owt"))
    p.add_argument("--val-frac", type=float, default=0.0005)
    p.add_argument("--num-proc", type=int, default=8)
    p.add_argument("--num-proc-load", type=int, default=8)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    enc = gpt2_encoder()

    print("loading openwebtext (Skylion007/openwebtext mirror)...")
    ds = load_dataset(
        "Skylion007/openwebtext",
        num_proc=args.num_proc_load,
        trust_remote_code=True,
    )
    split = ds["train"].train_test_split(test_size=args.val_frac, seed=2357, shuffle=True)
    split["val"] = split.pop("test")

    def tokenize(example):
        ids = enc.encode_ordinary(example["text"])
        ids.append(EOT_ID)
        return {"ids": ids, "len": len(ids)}

    tokenized = split.map(
        tokenize,
        remove_columns=["text"],
        desc="tokenizing",
        num_proc=args.num_proc,
    )

    for name, dset in tokenized.items():
        total = int(np.sum(dset["len"], dtype=np.int64))
        out_path = args.out / f"{name}.bin"
        arr = np.memmap(out_path, dtype=np.uint16, mode="w+", shape=(total,))
        total_batches = 1024
        idx = 0
        for batch_idx in tqdm(range(total_batches), desc=f"writing {out_path.name}"):
            batch = dset.shard(
                num_shards=total_batches,
                index=batch_idx,
                contiguous=True,
            ).with_format("numpy")
            chunk = np.concatenate(batch["ids"])
            arr[idx : idx + len(chunk)] = chunk
            idx += len(chunk)
        arr.flush()
        print(f"{out_path}: {total:,} tokens")


if __name__ == "__main__":
    main()
